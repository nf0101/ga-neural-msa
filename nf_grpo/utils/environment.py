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

from nf_grpo.utils.scoring import compute_cs_score, compute_sp_score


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
    """

    def __init__(
        self,
        config,
        device: torch.device | str,
        all_gap_column_penalty: float | None = None,
    ):
        super().__init__(config, device)
        # Default: use the same magnitude as gap_open, so an all-gap
        # column is charged as if at least one opened gap sat there.
        if all_gap_column_penalty is None:
            all_gap_column_penalty = self.gap_open_penalty
        self.all_gap_column_penalty = all_gap_column_penalty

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
        occupied = residue.any(dim=1)  # (B, L)
        idx = torch.arange(aligned.shape[2], device=aligned.device)
        last = torch.where(occupied, idx, torch.full_like(idx, -1)).max(dim=1).values
        beyond = idx.unsqueeze(0) > last.unsqueeze(1)  # (B, L)
        aligned = aligned.masked_fill(beyond.unsqueeze(1), self.pad_token)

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

        width = (last + 1).clamp(min=1).float()  # (B,) larghezza per board
        cs_canvas = compute_cs_score(
            aligned,
            gap_token=self.gap_token,
            pad_token=self.pad_token,
        )  # % sulla larghezza del canvas
        em_scores = torch.round(cs_canvas * aligned.shape[2] / 100.0)  # colonne conservate
        cs_scores = em_scores / width * 100.0  # % sulla larghezza della board

        with torch.no_grad():
            metrics = {
                "SP": float(sp_scores.mean().item()),
                "CS": float(cs_scores.mean().item()),
                "AL": float(width.mean().item()),
                "EM": float(em_scores.mean().item()),
            }

        return sp_scores, metrics