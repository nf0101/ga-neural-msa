"""
Canonical GRPO trainer (one-shot variant).

Faithful implementation of the GRPO objective from
Shao et al. 2024 ("DeepSeekMath"), Equation 3:

    J_GRPO(theta) = E_{q ~ D, {o_i} ~ pi_old(.|q)} [
        (1/G) sum_i  (1/|o_i|) sum_t
            [ min( r_{i,t} A_i, clip(r_{i,t}, 1-eps, 1+eps) A_i )
              - beta * D_KL(pi_theta || pi_ref) ]
    ]

where:
    r_{i,t}(theta) = pi_theta(o_{i,t} | q, o_{i,<t}) / pi_old(o_{i,t} | q, o_{i,<t})
    A_i = (R_i - mean(R)) / std(R)        # group-relative z-score
    D_KL is Schulman's unbiased estimator (Eq. 4 of the paper):
        D_KL ≈ exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1

One-shot specialization
-----------------------
In our setting the "trajectory" o_i is a single joint action over a
2D board of shape (Rows, Len) rather than an autoregressive token
sequence. Consequently:
    * The outer sum over t becomes a sum over (Rows, Len) slots.
    * |o_i| becomes the number of valid slots in the mask.
    * Sampling G independent rollouts from pi_old given the same state
      is achieved by `repeat_interleave(G)` of the state tensor.

Non-features (by design)
------------------------
This class implements the CANONICAL objective only. It deliberately
does NOT include:
    * clip-higher (asymmetric clipping)
    * dynamic sampling (reward-std filtering)
    * token-level loss weighting
These are DAPO extensions and will live in a subclass in the next step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F

from ppo_grpo.agent.grpo_agent import GRPO_Agent

from nf_grpo.utils.reference_policy import ReferencePolicy


# --------------------------------------------------------------------- #
# Types                                                                 #
# --------------------------------------------------------------------- #
@dataclass
class GRPOConfig:
    """Hyperparameters for the canonical GRPO trainer."""
    group_size: int = 8                # G: number of rollouts per state
    grpo_epochs: int = 4               # mu: inner epochs per batch
    clip_eps: float = 0.2              # PPO clip epsilon
    kl_coef: float = 0.01              # beta: KL penalty weight (mobile ref)
    kl_coef_warmstart: float = 0.0     # NEW: KL penalty weight against the
                                       #      frozen warm-start teacher policy.
                                       #      Set to >0 (e.g. 0.1) when passing
                                       #      a `warmstart_ref` to the trainer
                                       #      to prevent catastrophic
                                       #      forgetting of the teacher.
    entropy_coef: float = 0.0          # optional entropy bonus (paper: 0)
    ref_update_freq: int = 500         # iterations between pi_ref refreshes
    grad_clip_norm: float = 1.0        # gradient clipping threshold
    min_group_std: float = 1e-8        # numerical guard for advantage z-score


@dataclass
class GRPOStepMetrics:
    """Scalar metrics emitted by one call to `train_step`."""
    loss: float
    policy_loss: float
    kl_loss: float
    kl_loss_warmstart: float = 0.0   # NEW: 0.0 when no warmstart_ref passed.
    entropy: float = 0.0
    avg_reward: float = 0.0
    min_reward: float = 0.0
    max_reward: float = 0.0
    group_std_mean: float = 0.0
    approx_kl: float = 0.0
    ratio_mean: float = 0.0
    clip_fraction: float = 0.0
    extras: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        out = {
            "loss": self.loss,
            "policy_loss": self.policy_loss,
            "kl_loss": self.kl_loss,
            "kl_loss_warmstart": self.kl_loss_warmstart,
            "entropy": self.entropy,
            "avg_reward": self.avg_reward,
            "min_reward": self.min_reward,
            "max_reward": self.max_reward,
            "group_std_mean": self.group_std_mean,
            "approx_kl": self.approx_kl,
            "ratio_mean": self.ratio_mean,
            "clip_fraction": self.clip_fraction,
        }
        out.update(self.extras)
        return out


# Type alias for the reward function signature.
# Takes a (B*G, R, L) state tensor and a (B*G, R, L) action tensor,
# returns a (B*G,) reward tensor and a dict of extra metrics.
#
# This signature is INTENTIONALLY identical to the signature of
# `ppo_grpo.vect_env.VectorizedEnvironment.evaluate_batch`, so in the
# normal case you pass `env.evaluate_batch` directly:
#
#     env = VectorizedEnvironment(config, device="cuda")
#     trainer = GRPOTrainerCanonical(agent, env.evaluate_batch, ...)
#
# NOTE on input format: `state` here must be the SANITIZED raw sequences
# (i.e., `IntegerStatePreprocessor(..., sanitize=True)` output), because
# `VectorizedEnvironment.reconstruct_alignment` assumes the gap positions
# are dictated solely by `gap_counts` (the action), not by pre-existing
# gaps in the state. The factory's default config already enforces this.
RewardFn = Callable[
    [torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, dict[str, float]]
]


# --------------------------------------------------------------------- #
# Trainer                                                               #
# --------------------------------------------------------------------- #
class GRPOTrainerCanonical:
    """
    Canonical GRPO training loop.

    Args:
        agent: The GRPO_Agent holding the trainable actor + optimizer.
        reward_fn: Callable that scores a batch of (state, actions) and
            returns per-rollout rewards. In production this is normally
            `VectorizedEnvironment.evaluate_batch` bound method, which
            has a signature identical to `RewardFn`:

                from ppo_grpo.vect_env import VectorizedEnvironment
                env = VectorizedEnvironment(config, device=device)
                trainer = GRPOTrainerCanonical(agent, env.evaluate_batch)

            For tests or custom reward shaping you can pass any callable
            matching the `RewardFn` type alias.
        config: GRPOConfig with all hyperparameters.
        device: Torch device for tensor placement.

    The trainer is agnostic to the data pipeline: the caller provides
    `state` tensors (already preprocessed and sanitized) to `train_step`
    directly. This keeps the loop testable in isolation and the env
    swappable.
    """

    def __init__(
        self,
        agent: GRPO_Agent,
        reward_fn: RewardFn,
        config: GRPOConfig | None = None,
        device: str | torch.device = "cpu",
        warmstart_ref: ReferencePolicy | None = None,
    ):
        self.agent = agent
        self.reward_fn = reward_fn
        self.config = config or GRPOConfig()
        self.device = torch.device(device)

        # Reference policy: frozen snapshot of the current actor. This
        # is the "mobile" reference that gets refreshed periodically
        # (see ref_update_freq). It stabilizes the RL update.
        self.ref_policy = ReferencePolicy(agent.actor).to(self.device)

        # Optional FROZEN warm-start teacher. Unlike `ref_policy`, this
        # is NEVER refreshed during training. It anchors the policy to
        # the supervised warm-start distribution (e.g. MUSCLE-trained)
        # and prevents catastrophic forgetting. Leave None for
        # from-scratch GRPO.
        self.warmstart_ref = warmstart_ref
        if self.warmstart_ref is not None:
            # Caller is responsible for constructing the ref on the
            # correct device; we just make sure it's there.
            self.warmstart_ref.to(self.device)

        # Global step counter, used to decide when to refresh pi_ref.
        self._step_count: int = 0

    # ------------------------------------------------------------------ #
    # Core training step                                                  #
    # ------------------------------------------------------------------ #
    def train_step(self, state: torch.Tensor) -> GRPOStepMetrics:
        """
        Execute one GRPO update on a batch of states.

        Args:
            state: (Batch, Rows, Len) long tensor with the preprocessed
                sub-boards to align. Must already be on `self.device`.

        Returns:
            GRPOStepMetrics with diagnostic scalars.
        """
        cfg = self.config
        G = cfg.group_size
        B = state.shape[0]

        # ------------------------------------------------------------- #
        # Phase 1: Experience collection with pi_old                     #
        # ------------------------------------------------------------- #
        # Expand each state G times: (B, R, L) -> (B*G, R, L).
        state_rep = state.repeat_interleave(G, dim=0)
        mask_rep = self.agent.build_mask(state_rep)

        with torch.no_grad():
            # Sample actions from the current policy (this freezes
            # pi_old implicitly as the parameters at collection time).
            dist_old = self.agent.actor.get_distribution(
                state_rep, mask=mask_rep
            )
            actions = dist_old.sample()                   # (B*G, R, L) long
            log_probs_old = dist_old.log_prob(actions)     # (B*G, R, L)

            # Evaluate rollouts to get scalar rewards.
            rewards, env_extras = self.reward_fn(state_rep, actions)
            rewards = rewards.to(self.device)

            # Reference policy log-probs (for KL term).
            log_probs_ref = self.ref_policy.log_prob(
                state_rep, actions, mask=mask_rep
            )

            # Optional frozen warm-start reference log-probs.
            # If present, we also penalize drift from the supervised
            # warm-start distribution, preventing catastrophic forgetting
            # of the teacher (e.g. MUSCLE) during RL fine-tuning.
            if self.warmstart_ref is not None:
                log_probs_ws = self.warmstart_ref.log_prob(
                    state_rep, actions, mask=mask_rep
                )
            else:
                log_probs_ws = None

        # ------------------------------------------------------------- #
        # Group-relative advantage                                       #
        # ------------------------------------------------------------- #
        # Reshape to (B, G) then z-score within each group.
        r_grouped = rewards.view(B, G)                    # (B, G)
        r_mean = r_grouped.mean(dim=1, keepdim=True)      # (B, 1)
        r_std = r_grouped.std(dim=1, keepdim=True)        # (B, 1)
        r_std_safe = r_std.clamp(min=cfg.min_group_std)
        adv_grouped = (r_grouped - r_mean) / r_std_safe    # (B, G)
        advantages = adv_grouped.reshape(B * G)           # (B*G,)

        # ------------------------------------------------------------- #
        # Phase 2: Policy update (inner loop)                            #
        # ------------------------------------------------------------- #
        # We accumulate averaged metrics across the inner epochs.
        total_loss = 0.0
        total_policy_loss = 0.0
        total_kl_loss = 0.0
        total_kl_loss_ws = 0.0          # NEW: KL against warm-start ref
        total_entropy = 0.0
        total_ratio = 0.0
        total_approx_kl = 0.0
        total_clip_frac = 0.0

        float_mask = mask_rep.to(dtype=log_probs_old.dtype)
        n_valid_per_rollout = float_mask.sum(dim=(1, 2)).clamp(min=1.0)

        for _ in range(cfg.grpo_epochs):
            # Current policy distribution (with gradients).
            dist_new = self.agent.actor.get_distribution(
                state_rep, mask=mask_rep
            )
            log_probs_new = dist_new.log_prob(actions)     # (B*G, R, L)

            # Importance sampling ratio r_{i,t} per slot.
            log_ratio_per_slot = log_probs_new - log_probs_old  # (B*G, R, L)
            ratio_per_slot = log_ratio_per_slot.exp()

            # Broadcast advantage (B*G,) to (B*G, R, L).
            adv_broadcast = advantages.view(-1, 1, 1)

            # Per-slot unclipped and clipped surrogate.
            surr1 = ratio_per_slot * adv_broadcast
            surr2 = torch.clamp(
                ratio_per_slot, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps
            ) * adv_broadcast

            # Per-slot minimum (conservative update).
            per_slot_surrogate = torch.min(surr1, surr2)

            # Paper's normalization: first average within each rollout
            # over its valid slots, then average over rollouts.
            per_rollout_surrogate = (
                (per_slot_surrogate * float_mask).sum(dim=(1, 2))
                / n_valid_per_rollout
            )                                               # (B*G,)
            policy_loss = -per_rollout_surrogate.mean()

            # Schulman's unbiased KL estimator.
            # log_ref_over_new = log(pi_ref / pi_theta)
            log_ref_over_new = log_probs_ref - log_probs_new
            kl_per_slot = (
                log_ref_over_new.exp() - log_ref_over_new - 1.0
            )
            kl_per_rollout = (
                (kl_per_slot * float_mask).sum(dim=(1, 2))
                / n_valid_per_rollout
            )
            kl_loss = kl_per_rollout.mean()

            # Same estimator against the frozen warm-start reference,
            # when provided. This is the anti-forgetting anchor.
            if log_probs_ws is not None and cfg.kl_coef_warmstart > 0.0:
                log_ws_over_new = log_probs_ws - log_probs_new
                kl_ws_per_slot = (
                    log_ws_over_new.exp() - log_ws_over_new - 1.0
                )
                kl_ws_per_rollout = (
                    (kl_ws_per_slot * float_mask).sum(dim=(1, 2))
                    / n_valid_per_rollout
                )
                kl_loss_warmstart = kl_ws_per_rollout.mean()
            else:
                kl_loss_warmstart = torch.tensor(0.0, device=state.device)

            # Optional entropy bonus.
            if cfg.entropy_coef > 0.0:
                entropy_per_slot = dist_new.entropy()
                entropy_per_rollout = (
                    (entropy_per_slot * float_mask).sum(dim=(1, 2))
                    / n_valid_per_rollout
                )
                entropy_term = entropy_per_rollout.mean()
            else:
                entropy_term = torch.tensor(0.0, device=state.device)

            # Total loss: minimize -J_GRPO = -surrogate + beta*KL
            # (with a minus sign on entropy for maximization bonus).
            # When a warmstart teacher is present, add an additional
            # KL anchor term to prevent catastrophic forgetting.
            loss = (
                policy_loss
                + cfg.kl_coef * kl_loss
                + cfg.kl_coef_warmstart * kl_loss_warmstart
                - cfg.entropy_coef * entropy_term
            )

            # Gradient step.
            self.agent.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.agent.actor.parameters(), cfg.grad_clip_norm
            )
            self.agent.optimizer.step()

            # Diagnostics for this inner epoch.
            with torch.no_grad():
                # Approximate KL between pi_new and pi_old (PPO-style).
                approx_kl = (
                    (ratio_per_slot - 1.0 - log_ratio_per_slot)
                    * float_mask
                ).sum() / float_mask.sum().clamp(min=1.0)

                # Fraction of slots whose ratio fell outside the clip.
                clipped = (
                    (ratio_per_slot < (1.0 - cfg.clip_eps))
                    | (ratio_per_slot > (1.0 + cfg.clip_eps))
                ).to(float_mask.dtype) * float_mask
                clip_fraction = (
                    clipped.sum() / float_mask.sum().clamp(min=1.0)
                )

                ratio_mean = (
                    (ratio_per_slot * float_mask).sum()
                    / float_mask.sum().clamp(min=1.0)
                )

            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_kl_loss += kl_loss.item()
            total_kl_loss_ws += kl_loss_warmstart.item()
            total_entropy += entropy_term.item()
            total_ratio += ratio_mean.item()
            total_approx_kl += approx_kl.item()
            total_clip_frac += clip_fraction.item()

        # ------------------------------------------------------------- #
        # Periodic reference refresh                                     #
        # ------------------------------------------------------------- #
        self._step_count += 1
        if self._step_count % cfg.ref_update_freq == 0:
            self.ref_policy.update(self.agent.actor)

        # ------------------------------------------------------------- #
        # Aggregate metrics                                              #
        # ------------------------------------------------------------- #
        n = cfg.grpo_epochs
        return GRPOStepMetrics(
            loss=total_loss / n,
            policy_loss=total_policy_loss / n,
            kl_loss=total_kl_loss / n,
            kl_loss_warmstart=total_kl_loss_ws / n,
            entropy=total_entropy / n,
            avg_reward=rewards.mean().item(),
            min_reward=rewards.min().item(),
            max_reward=rewards.max().item(),
            group_std_mean=r_std.mean().item(),
            approx_kl=total_approx_kl / n,
            ratio_mean=total_ratio / n,
            clip_fraction=total_clip_frac / n,
            extras=env_extras,
        )