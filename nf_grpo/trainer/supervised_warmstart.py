"""
Supervised trainer for the warm-start phase.

Trains the GRPO agent's actor to mimic MUSCLE-produced alignments via
cross-entropy on per-slot gap-count predictions. This gives the policy
a non-trivial starting point before RL, breaking the "always zero" or
"always five" attractors we've observed empirically.

Loss: cross-entropy with label smoothing.
    - Labels are clipped in [0, max_gaps] (already done at dataset build).
    - Label smoothing 0.1 spreads 0.1 probability uniformly over the
      other classes, reducing overconfidence and giving GRPO room to
      refine after the supervised phase.

The trainer is deliberately minimal: no rollout, no advantage, no
reference policy. It only needs (state, target) and a device.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SupervisedConfig:
    """Configuration for SupervisedWarmStartTrainer."""
    lr: float = 1e-4
    label_smoothing: float = 0.1
    grad_clip_norm: float = 1.0
    weight_decay: float = 0.0
    gap_class_weight: float = 1.0

class SupervisedWarmStartTrainer:
    """
    Cross-entropy trainer for the actor. Uses label smoothing and
    gradient clipping for stability.

    Interoperability with the GRPO trainer:
        - Operates on the same `agent.actor` (shared state_dict).
        - Uses `agent.actor.get_logits(state, mask=...)` to obtain
          per-position logits of shape (B, R, L, C).
        - After training, the actor is ready to be passed to
          `GRPOTrainerCanonical` without modification.
    """

    def __init__(
        self,
        agent,
        config: SupervisedConfig | None = None,
        device: torch.device | str = "cpu",
    ):
        self.agent = agent
        self.config = config or SupervisedConfig()
        self.device = torch.device(device)

        # Only the actor has trainable params in this phase. The GRPO
        # trainer's optimizer will be rebuilt separately; here we use
        # a dedicated AdamW with a higher learning rate, appropriate
        # for supervised training from scratch.
        self.optimizer = torch.optim.AdamW(
            self.agent.actor.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

    # ------------------------------------------------------------------ #
    # Single training step                                                #
    # ------------------------------------------------------------------ #
    def train_step(
        self,
        state: torch.Tensor,
        target: torch.Tensor,
    ) -> dict[str, float]:
        """
        One batched cross-entropy update.

        Args:
            state:  (B, R, L) LongTensor of nucleotide integers.
            target: (B, R, L) LongTensor of target gap counts.

        Returns:
            metrics dict: loss, accuracy, perplexity (all float).
        """
        state = state.to(self.device)
        target = target.to(self.device)
        B, R, L = state.shape

        mask = self.agent.build_mask(state)                      # (B, R, L)
        dist = self.agent.actor.get_distribution(state, mask)    # Categorical
        logits = dist.logits                                     # (B, R, L, C)

        # Flatten (B, R, L, C) -> (B*R*L, C), and target similarly.
        C = logits.shape[-1]
        logits_flat = logits.reshape(-1, C)
        target_flat = target.reshape(-1)
        mask_flat = mask.reshape(-1).bool()

        # Only supervise positions inside the valid mask.
        valid_logits = logits_flat[mask_flat]
        valid_target = target_flat[mask_flat]

        weight = None
        if self.config.gap_class_weight != 1.0:
            weight = torch.ones(C, device=self.device)
            weight[1:] = self.config.gap_class_weight
        loss = F.cross_entropy(valid_logits, valid_target, weight=weight,
                               label_smoothing=self.config.label_smoothing)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.agent.actor.parameters(),
            self.config.grad_clip_norm,
        )
        self.optimizer.step()

        # Metrics computed without label smoothing for clarity.
        with torch.no_grad():
            preds = valid_logits.argmax(dim=-1)
            accuracy = (preds == valid_target).float().mean().item()
            ce_nosmooth = F.cross_entropy(valid_logits, valid_target)
            perplexity = torch.exp(ce_nosmooth).item()
            nz = valid_target > 0
            nz_recall = (preds[nz] == valid_target[nz]).float().mean().item() if nz.any() else 0.0
            fp_rate = (preds[~nz] > 0).float().mean().item() if (~nz).any() else 0.0

        return {"loss": float(loss.item()), "accuracy": float(accuracy),
                "perplexity": float(perplexity),
                "nz_recall": nz_recall, "fp_rate": fp_rate}

    # ------------------------------------------------------------------ #
    # Validation (no update)                                              #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def evaluate(
        self,
        state: torch.Tensor,
        target: torch.Tensor,
    ) -> dict[str, float]:
        """Same as train_step but without gradient update."""
        state = state.to(self.device)
        target = target.to(self.device)

        mask = self.agent.build_mask(state)
        dist = self.agent.actor.get_distribution(state, mask)
        logits = dist.logits
        C = logits.shape[-1]
        logits_flat = logits.reshape(-1, C)
        target_flat = target.reshape(-1)
        mask_flat = mask.reshape(-1).bool()

        valid_logits = logits_flat[mask_flat]
        valid_target = target_flat[mask_flat]

        loss = F.cross_entropy(valid_logits, valid_target)
        preds = valid_logits.argmax(dim=-1)
        accuracy = (preds == valid_target).float().mean().item()

        return {
            "loss": float(loss.item()),
            "accuracy": float(accuracy),
            "perplexity": float(torch.exp(loss).item()),
        }