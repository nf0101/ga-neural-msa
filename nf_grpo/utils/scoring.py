"""
MSA scoring functions for nf_grpo.

Drop-in replacement for `scoring.batch_scoring` from the colleague's
project, with one critical fix:

    A column where ALL rows contain a gap token is now PENALIZED.

Why this matters
----------------
The original `compute_sp_score` from the sibling package treats
gap-vs-gap comparisons as score zero, which is the standard in MSA
literature. In isolation this is correct. But combined with our
environment's reconstruction ("apply gap_counts per row, independently,
then build a canvas sized to the widest row"), it produces a silent
bug: if every row gets the SAME gap_counts pattern, all rows end up
shifted identically, so their nucleotides remain column-aligned while
the "space between" becomes whole columns of gaps. Those columns are
ignored by the original scoring, making actions like [5, 5, 5, ...]
produce the exact same reward as [0, 0, 0, ...]. The policy gradient
then cannot distinguish between these policies and converges to any
of the infinite equally-scored constants.

The fix: add a per-column penalty for columns where every row is a
gap. Those columns are biologically meaningless (they don't align
anything) and mechanically useless (they only inflate alignment
length). Penalizing them breaks the degeneracy.

API compatibility
-----------------
`compute_sp_score` matches the signature of
`scoring.batch_scoring.compute_sp_score` and adds one optional keyword
argument, `all_gap_column_penalty`. Passing the default (None) yields
the original behavior; passing a negative value activates the fix.

`compute_cs_score` is reproduced verbatim from the sibling package:
the original is correct and this copy makes the module self-contained.
"""
from __future__ import annotations

import torch


def compute_sp_score(
    aligned_seqs: torch.Tensor,
    *,
    gap_token: int,
    pad_token: int,
    match_reward: float = 4.0,
    mismatch_penalty: float = -4.0,
    gap_open_penalty: float = -4.0,
    gap_extend_penalty: float | None = None,
    all_gap_column_penalty: float | None = None,
) -> torch.Tensor:
    """
    Sum-of-Pairs score with an optional penalty on all-gap columns.

    Args:
        aligned_seqs: (B, R, L) integer tensor of aligned sequences.
        gap_token: integer id of the gap token.
        pad_token: integer id of the padding token.
        match_reward: added per (row_i, row_j, col) match.
        mismatch_penalty: added per mismatch.
        gap_open_penalty: added per gap-opening position.
        gap_extend_penalty: if not None, enables affine gap scoring;
            all positions in a gap run after the first are charged this
            (usually smaller magnitude) penalty instead of `gap_open`.
        all_gap_column_penalty: if not None, each column where EVERY
            row is a gap token is charged this value once per batch
            element. Use a negative number (e.g., -4 or -8).

    Returns:
        (B,) float tensor with total SP score per batch element.
    """
    B, R, L = aligned_seqs.shape
    device = aligned_seqs.device

    # --------------------------------------------------------------- #
    # Pairwise broadcasting                                            #
    # --------------------------------------------------------------- #
    seqs_i = aligned_seqs.unsqueeze(2)          # (B, R, 1, L)
    seqs_j = aligned_seqs.unsqueeze(1)          # (B, 1, R, L)

    is_gap_i = seqs_i == gap_token
    is_gap_j = seqs_j == gap_token
    is_pad_i = seqs_i == pad_token
    is_pad_j = seqs_j == pad_token

    valid = ~(is_pad_i | is_pad_j)

    matches = (seqs_i == seqs_j) & ~is_gap_i & ~is_gap_j
    mismatches = (seqs_i != seqs_j) & ~is_gap_i & ~is_gap_j
    gaps_xor = is_gap_i ^ is_gap_j              # exactly one is gap

    # --------------------------------------------------------------- #
    # Gap scoring: affine or flat                                      #
    # --------------------------------------------------------------- #
    if gap_extend_penalty is not None:
        prev_gap_i = torch.nn.functional.pad(
            is_gap_i[..., :-1], (1, 0), value=False
        )
        prev_gap_j = torch.nn.functional.pad(
            is_gap_j[..., :-1], (1, 0), value=False
        )

        i_gap_vs_res = is_gap_i & ~is_gap_j
        j_gap_vs_res = is_gap_j & ~is_gap_i

        i_open = i_gap_vs_res & ~prev_gap_i
        i_extend = i_gap_vs_res & prev_gap_i
        j_open = j_gap_vs_res & ~prev_gap_j
        j_extend = j_gap_vs_res & prev_gap_j

        gap_open = i_open | j_open
        gap_extend = i_extend | j_extend

        gap_scores = (
            gap_open.float() * gap_open_penalty
            + gap_extend.float() * gap_extend_penalty
        )
    else:
        gap_scores = gaps_xor.float() * gap_open_penalty

    # --------------------------------------------------------------- #
    # Per-element score and aggregation                                #
    # --------------------------------------------------------------- #
    scores = (
        matches.float() * match_reward
        + mismatches.float() * mismatch_penalty
        + gap_scores
    ) * valid.float()

    # Sum over L -> (B, R, R)
    pair_matrix = scores.sum(dim=3)

    # Upper triangle only (unique pairs).
    triu = torch.ones((R, R), device=device).triu(diagonal=1)
    pair_totals = (pair_matrix * triu).sum(dim=(1, 2))        # (B,)

    # --------------------------------------------------------------- #
    # All-gap column penalty (the fix)                                 #
    # --------------------------------------------------------------- #
    if all_gap_column_penalty is not None:
        # True where the column is gap in every row of that batch item.
        is_gap = aligned_seqs == gap_token                     # (B, R, L)
        all_gap_col = is_gap.all(dim=1)                        # (B, L)
        # Also require that the column is not entirely padding (padding
        # columns are already ignored by the validity mask above, and
        # they should not trigger this extra penalty).
        is_pad = aligned_seqs == pad_token
        all_pad_col = is_pad.all(dim=1)                        # (B, L)
        true_all_gap = all_gap_col & ~all_pad_col              # (B, L)

        n_all_gap_cols = true_all_gap.float().sum(dim=1)       # (B,)
        pair_totals = pair_totals + n_all_gap_cols * all_gap_column_penalty

    return pair_totals


def compute_cs_score(
    aligned_seqs: torch.Tensor,
    *,
    gap_token: int,
    pad_token: int,
) -> torch.Tensor:
    """
    Column Score: percentage of columns that are fully conserved.

    A column is "conserved" iff all rows contain the same non-gap,
    non-padding residue. Identical to the sibling package's version;
    included here so this module is self-contained.

    Returns:
        (B,) float tensor in [0, 100].
    """
    B, R, L = aligned_seqs.shape

    ref_row = aligned_seqs[:, 0:1, :]
    matches_ref = aligned_seqs == ref_row                      # (B, R, L)
    all_identical = matches_ref.all(dim=1)                     # (B, L)

    has_gap = (aligned_seqs == gap_token).any(dim=1)
    has_pad = (aligned_seqs == pad_token).any(dim=1)

    conserved = all_identical & ~has_gap & ~has_pad
    n_conserved = conserved.float().sum(dim=1)
    return (n_conserved / (L + 1e-8)) * 100.0


def compute_em(
    aligned_seqs: torch.Tensor,
    *,
    gap_token: int,
    pad_token: int,
) -> torch.Tensor:
    ref_row = aligned_seqs[:, 0:1, :]
    all_identical = (aligned_seqs == ref_row).all(dim=1)
    has_gap = (aligned_seqs == gap_token).any(dim=1)
    has_pad = (aligned_seqs == pad_token).any(dim=1)
    conserved = all_identical & ~has_gap & ~has_pad
    return conserved.float().sum(dim=1)


def compute_official_sp(
    aligned_seqs: torch.Tensor,
    *,
    gap_token: int,
    pad_token: int,
    match_reward: float = 4.0,
    mismatch_penalty: float = -4.0,
    gap_penalty: float = -4.0,
) -> torch.Tensor:
    B, R, L = aligned_seqs.shape
    device = aligned_seqs.device
    if R == 0 or L == 0:
        return torch.zeros(B, dtype=torch.float32, device=device)

    cleaned = aligned_seqs.clone()
    cleaned[cleaned == pad_token] = gap_token
    occupied = (cleaned != gap_token).any(dim=1)
    idx = torch.arange(L, device=device)
    last = torch.where(occupied, idx, torch.full_like(idx, -1)).max(dim=1).values
    in_bounds = idx.unsqueeze(0) <= last.unsqueeze(1)

    seqs_i = cleaned.unsqueeze(2)
    seqs_j = cleaned.unsqueeze(1)
    gaps_or = (seqs_i == gap_token) | (seqs_j == gap_token)
    matches = (seqs_i == seqs_j) & ~gaps_or
    mismatches = (seqs_i != seqs_j) & ~gaps_or

    scores = (
        matches.float() * match_reward
        + mismatches.float() * mismatch_penalty
        + gaps_or.float() * gap_penalty
    ) * in_bounds.unsqueeze(1).unsqueeze(2).float()

    pair_matrix = scores.sum(dim=3)
    triu = torch.ones((R, R), device=device).triu(diagonal=1)
    pair_totals = (pair_matrix * triu).sum(dim=(1, 2))
    return pair_totals


def compute_soft_em(
    aligned_seqs: torch.Tensor,
    *,
    gap_token: int,
    pad_token: int,
) -> torch.Tensor:
    B, R, L = aligned_seqs.shape
    device = aligned_seqs.device
    if R == 0 or L == 0:
        return torch.zeros(B, dtype=torch.float32, device=device)

    is_res = (aligned_seqs != gap_token) & (aligned_seqs != pad_token)
    same_res = (
        (aligned_seqs.unsqueeze(2) == aligned_seqs.unsqueeze(1))
        & is_res.unsqueeze(2)
        & is_res.unsqueeze(1)
    )
    max_count = same_res.sum(dim=2).max(dim=1).values.float()
    purity = max_count / float(R)
    bonus = torch.clamp(purity - 0.5, min=0.0)
    return bonus.sum(dim=1)
