"""
Environment wrapper with corrected MSA scoring.

`NFGRPOEnvironment` reuses the colleague's `VectorizedEnvironment.
reconstruct_alignment` (which is correct: it scatters nucleotides onto
a canvas with proper shifts) and replaces only the scoring step with
our own module, which penalizes all-gap columns.

The public interface is identical to `VectorizedEnvironment`:

    env = NFGRPOEnvironment(config, device="cuda")
    rewards, metrics = env.evaluate_batch(state, actions)

So it can be passed directly to `GRPOTrainerCanonical` in place of
the sibling-package environment:

    trainer = GRPOTrainerCanonical(agent, env.evaluate_batch, ...)

No trainer modifications are required.
"""
from __future__ import annotations

import torch

from ppo_grpo.vect_env import VectorizedEnvironment

from nf_grpo.utils.scoring import (
    compute_em,
    compute_official_sp,
    compute_soft_em,
    compute_sp_score,
)


class NFGRPOEnvironment(VectorizedEnvironment):
    """
    Extension of `VectorizedEnvironment` whose `evaluate_batch` method
    uses `nf_grpo.utils.scoring` instead of `scoring.batch_scoring`.

    The reconstruction (scatter) logic is inherited unchanged.

    Args:
        config: same config object used by the parent.
        device: same as parent.
        all_gap_column_penalty: applied to each column where every row
            is a gap token. Defaults to matching `gap_open_penalty`,
            i.e. a "free" column is charged as if it had opened a gap.
            Pass None (or 0.0) to disable the fix and reproduce the
            colleague's behavior.
        sp_mode: base SP definition ("env" or "official").
        sp_coef: weight for SP in the combined reward.
        em_coef: weight for EM in the combined reward.
        soft_em_coef: weight for soft EM in the combined reward.
        cs_coef: weight for CS in the combined reward.
        group_size: optional GRPO group size for intra-group std metrics.
    """

    def __init__(
        self,
        config,
        device: torch.device | str,
        all_gap_column_penalty: float | None = None,
        sp_mode: str = "env",
        sp_coef: float = 1.0,
        em_coef: float = 0.0,
        soft_em_coef: float = 0.0,
        cs_coef: float = 0.0,
        group_size: int | None = None,
    ):
        super().__init__(config, device)
        if sp_mode not in ("env", "official"):
            raise ValueError(f"Unsupported sp_mode: {sp_mode}")
        # Default: use the same magnitude as gap_open, so an all-gap
        # column is charged as if at least one opened gap sat there.
        if all_gap_column_penalty is None:
            all_gap_column_penalty = self.gap_open_penalty
        self.all_gap_column_penalty = all_gap_column_penalty
        self.sp_mode = sp_mode
        self.sp_coef = sp_coef
        self.em_coef = em_coef
        self.soft_em_coef = soft_em_coef
        self.cs_coef = cs_coef
        self.group_size = group_size
        self.official_gap_penalty = float(getattr(config, "GAP_PENALTY", -4.0))
        self.last_metrics: dict[str, float] = {}

    def _group_std_mean(self, values: torch.Tensor) -> float:
        g = self.group_size
        if g is None or g <= 1 or values.numel() % g != 0:
            return 0.0
        grouped = values.view(-1, g)
        return float(grouped.std(dim=1, unbiased=False).mean().item())

    def evaluate_batch(
        self,
        raw_seqs: torch.Tensor,
        gap_counts: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Build the alignment and score it with our fixed scoring.

        Returns:
            (rewards, metrics) with the same types as
            `VectorizedEnvironment.evaluate_batch`.
        """
        aligned = self.reconstruct_alignment(raw_seqs, gap_counts)
        residue = (aligned != self.gap_token) & (aligned != self.pad_token)
        occupied = residue.any(dim=1) # (B, L)
        idx = torch.arange(aligned.shape[2], device=aligned.device)
        last = torch.where(occupied, idx, torch.full_like(idx, -1)).max(dim=1).values
        beyond = idx.unsqueeze(0) > last.unsqueeze(1) # (B, L)
        aligned = aligned.masked_fill(beyond.unsqueeze(1), self.pad_token)

        if self.sp_mode == "official":
            sp_scores = compute_official_sp(
                aligned,
                gap_token=self.gap_token,
                pad_token=self.pad_token,
                match_reward=self.match_reward,
                mismatch_penalty=self.mismatch_penalty,
                gap_penalty=self.official_gap_penalty,
            )
        else:
            sp_scores = compute_sp_score(
                aligned,
                gap_token=self.gap_token,
                pad_token=self.pad_token,
                match_reward=self.match_reward,
                mismatch_penalty=self.mismatch_penalty,
                gap_open_penalty=self.gap_open_penalty,
                gap_extend_penalty=self.gap_extend_penalty,
                all_gap_column_penalty=self.all_gap_column_penalty,
            )

        width = (last + 1).clamp(min=1).float() # (B,) larghezza per board
        em_scores = compute_em(
            aligned,
            gap_token=self.gap_token,
            pad_token=self.pad_token,
        )
        soft_em_scores = compute_soft_em(
            aligned,
            gap_token=self.gap_token,
            pad_token=self.pad_token,
        )
        cs_scores = em_scores / width

        rewards = (
            self.sp_coef * sp_scores
            + self.em_coef * em_scores
            + self.soft_em_coef * soft_em_scores
            + self.cs_coef * cs_scores
        )

        with torch.no_grad():
            metrics = {
                "SP": float(sp_scores.mean().item()),
                "SP_std": self._group_std_mean(sp_scores),
                "EM": float(em_scores.mean().item()),
                "EM_std": self._group_std_mean(em_scores),
                "softEM": float(soft_em_scores.mean().item()),
                "softEM_std": self._group_std_mean(soft_em_scores),
                "CS": float(cs_scores.mean().item()),
                "CS_std": self._group_std_mean(cs_scores),
                "AL": float(width.mean().item()),
                "reward": float(rewards.mean().item()),
                "reward_std": self._group_std_mean(rewards),
            }

        self.last_metrics = metrics
        return rewards, metrics