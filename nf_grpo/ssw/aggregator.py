"""
MSA-level aggregator: combines pairwise soft Needleman-Wunsch scores
into a single differentiable Sum-of-Pairs (SP) score.

Given per-position embeddings of R rows of length L, this module:

    1. Enumerates all C(R, 2) unordered row pairs (i, j) with i < j.
    2. For each pair, computes a similarity matrix via
       `SimilarityModule` (shared across pairs).
    3. Runs `soft_nw_score` to get a (B,) pairwise score.
    4. Sums the pairwise scores into a single (B,) MSA-level score.

The resulting value is an end-to-end differentiable proxy for the
classical SP alignment score. Training minimizes `-sum(scores)` to
maximize alignment quality.

Why all-pairs and not star alignment
------------------------------------
All-pairs mirrors exactly the SP-score definition used throughout the
project for reward computation. Star alignment (picking one row as
"center") would introduce a dependency on the choice of center and
make the result non-symmetric in the input rows. All-pairs is
permutation-invariant in the rows of the board and therefore cleaner
both computationally and methodologically.

For R=3 this means 3 pair computations per forward pass; for R=6 it
means 15. Cost scales as O(R^2 * L^2) which is still cheap for the
dataset shapes we use (3x30 or 6x30).
"""
from __future__ import annotations

from itertools import combinations

import torch
import torch.nn as nn

from nf_grpo.ssw.similarity import SimilarityModule
from nf_grpo.ssw.soft_sw import soft_nw_score


class MSAPairwiseAggregator(nn.Module):
    """
    All-pairs soft NW aggregator for MSA scoring.

    Args:
        d_in: embedding dim of the backbone output (e.g. 128).
        d_proj: projection dim inside the shared SimilarityModule.
            Default = d_in.
        gap_open: absolute value of the gap-open penalty for soft NW.
        gap_extend: absolute value of the gap-extend penalty.
        init_scale: initial value of the learnable similarity scale.
        init_bias: initial value of the learnable similarity bias.
    """

    def __init__(
        self,
        d_in: int,
        d_proj: int | None = None,
        gap_open: float = 4.0,
        gap_extend: float = 1.0,
        init_scale: float = 1.0,
        init_bias: float = 0.0,
    ):
        super().__init__()
        self.similarity = SimilarityModule(
            d_in=d_in,
            d_proj=d_proj,
            init_scale=init_scale,
            init_bias=init_bias,
        )
        self.gap_open = float(gap_open)
        self.gap_extend = float(gap_extend)

    def forward(
        self,
        embeddings: torch.Tensor,
        tau: float | torch.Tensor = 1.0,
        return_pairwise: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the SP soft-NW score for a batch of MSA boards.

        Args:
            embeddings: (B, R, L, d_in) backbone outputs.
            tau: soft-NW temperature. Typically annealed during
                training (high early, low late).
            return_pairwise: if True, also return the per-pair scores
                (B, n_pairs) for diagnostics / visualization.

        Returns:
            sp_score: (B,) MSA-level sum-of-pairs soft score.
            (if return_pairwise) pairwise_scores: (B, n_pairs) tensor
                with per-pair scores in the same order as the pairs
                enumerated by `itertools.combinations(range(R), 2)`.
        """
        if embeddings.dim() != 4:
            raise ValueError(
                f"Expected 4D embeddings (B, R, L, d); got {embeddings.shape}"
            )
        B, R, L, d = embeddings.shape
        if R < 2:
            raise ValueError(
                f"Need at least 2 rows to compute pairwise alignments; "
                f"got R={R}"
            )

        # Enumerate all unordered pairs (i, j), i < j.
        pairs = list(combinations(range(R), 2))
        n_pairs = len(pairs)

        pair_scores = []
        for (i, j) in pairs:
            emb_i = embeddings[:, i]          # (B, L, d)
            emb_j = embeddings[:, j]          # (B, L, d)
            sim = self.similarity(emb_i, emb_j)   # (B, L, L)
            score = soft_nw_score(
                sim,
                tau=tau,
                gap_open=self.gap_open,
                gap_extend=self.gap_extend,
            )                                      # (B,)
            pair_scores.append(score)

        # Stack to (B, n_pairs), sum to (B,).
        pair_scores_tensor = torch.stack(pair_scores, dim=1)
        sp_score = pair_scores_tensor.sum(dim=1)

        if return_pairwise:
            return sp_score, pair_scores_tensor
        return sp_score

    @staticmethod
    def enumerate_pairs(n_rows: int) -> list[tuple[int, int]]:
        """
        Utility: list the (i, j) pairs in the same order used by
        `forward`. Useful for interpreting `return_pairwise=True`
        output.
        """
        return list(combinations(range(n_rows), 2))