"""
Soft global Needleman-Wunsch with affine gap penalty (optimized).

Drop-in replacement for the original `soft_nw_score` that eliminates
the inner sequential loop over `j` in the Y update, replacing it with
a single vectorized convolution-style logsumexp.

Math derivation for the Y loop elimination
------------------------------------------
Original update:
    Y[i, j] = tau * logsumexp((M[i, j-1] + go, Y[i, j-1] + ge) / tau)

Unrolling the Y-recursion (dropping the tau scaling for clarity):
    Y[i, j] = lse(M[i, j-1] + go,
                  lse(M[i, j-2] + go, Y[i, j-2] + ge) + ge)
            = lse(M[i, j-1] + go,
                  M[i, j-2] + go + ge,
                  Y[i, j-2] + 2*ge)
            = lse over k in [0, j-1] of M[i, k] + go + (j-1-k) * ge

Since all terms contain M at some k < j, Y[i, :] can be computed with
a single logsumexp across the k dimension for each j, in parallel.

Vectorized form
---------------
Let cost[j, k] = (j - 1 - k) * ge for k < j, else NEG_INF.
Then:
    Y[i, j] = tau * logsumexp_k((M[i, k] + go + cost[j, k]) / tau)

This is a (Ly,) x (Ly,) matmul-style reduction -- one kernel per row,
same total work but 30x fewer kernel launches.

The M and X updates remain row-vectorized as before. The outer loop
over i is preserved (30 iterations for 3x30 boards, acceptable).

Hard NW alignment (traceback)
-----------------------------
`hard_nw_align` runs the same DP with hard `max` instead of `logsumexp`
and reconstructs the optimal alignment via traceback. Used for
diagnostics: at low tau, soft NW converges to hard NW, so the hard
alignment is a faithful representation of what the trained model
"believes" the alignment should be.
"""
from __future__ import annotations

from typing import Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


NEG_INF: float = -1e4

# State indices for hard-NW traceback.
_M, _X, _Y = 0, 1, 2


def _safe_logsumexp(
    stack: torch.Tensor,
    tau: float | torch.Tensor,
) -> torch.Tensor:
    """tau * logsumexp(stack / tau, dim=-1)."""
    if isinstance(tau, (int, float)):
        tau_t = torch.as_tensor(float(tau), dtype=stack.dtype,
                                device=stack.device)
    else:
        tau_t = tau
    return tau_t * torch.logsumexp(stack / tau_t, dim=-1)


def soft_nw_score(
    similarity: torch.Tensor,
    tau: float | torch.Tensor = 1.0,
    gap_open: float = 4.0,
    gap_extend: float = 1.0,
) -> torch.Tensor:
    """
    Differentiable global Needleman-Wunsch alignment score with affine gap.

    Args:
        similarity: (B, Lx, Ly) per-cell match scores.
        tau: soft-max temperature. tau -> 0 recovers hard NW.
        gap_open: absolute gap-open penalty.
        gap_extend: absolute gap-extend penalty.

    Returns:
        (B,) tensor of soft alignment scores.
    """
    if similarity.ndim != 3:
        raise ValueError(
            f"similarity must be 3D (B, Lx, Ly); got shape {similarity.shape}"
        )
    B, Lx, Ly = similarity.shape
    device = similarity.device
    dtype = similarity.dtype

    go = torch.as_tensor(-float(gap_open), dtype=dtype, device=device)
    ge = torch.as_tensor(-float(gap_extend), dtype=dtype, device=device)

    s = F.pad(similarity, (1, 0, 1, 0), value=0.0)       # (B, Lx+1, Ly+1)

    j_idx = torch.arange(Ly + 1, device=device, dtype=dtype).unsqueeze(1)
    k_idx = torch.arange(Ly + 1, device=device, dtype=dtype).unsqueeze(0)
    valid_Y = (k_idx <= j_idx - 1)
    cost_Y = (j_idx - 1.0 - k_idx) * ge
    cost_Y = torch.where(
        valid_Y, cost_Y, torch.full_like(cost_Y, NEG_INF)
    )
    cost_Y_plus_go = cost_Y + go

    M_prev = torch.full((B, Ly + 1), NEG_INF, dtype=dtype, device=device)
    X_prev = torch.full((B, Ly + 1), NEG_INF, dtype=dtype, device=device)
    Y_prev = torch.full((B, Ly + 1), NEG_INF, dtype=dtype, device=device)
    M_prev[:, 0] = 0.0
    j_arange = torch.arange(1, Ly + 1, device=device, dtype=dtype)
    Y_prev[:, 1:] = go + (j_arange - 1.0) * ge

    for i in range(1, Lx + 1):
        i_scalar = float(i)
        M_curr = torch.full_like(M_prev, NEG_INF)
        X_curr = torch.full_like(X_prev, NEG_INF)
        X_curr[:, 0] = go + (i_scalar - 1.0) * ge

        M_diag = M_prev[:, :-1]
        X_diag = X_prev[:, :-1]
        Y_diag = Y_prev[:, :-1]
        diag_stack = torch.stack([M_diag, X_diag, Y_diag], dim=-1)
        M_curr[:, 1:] = s[:, i, 1:] + _safe_logsumexp(diag_stack, tau)

        M_up = M_prev[:, 1:]
        X_up = X_prev[:, 1:]
        up_stack = torch.stack([M_up + go, X_up + ge], dim=-1)
        X_curr[:, 1:] = _safe_logsumexp(up_stack, tau)

        M_for_Y = M_curr.unsqueeze(1)
        Y_arg = M_for_Y + cost_Y_plus_go.unsqueeze(0)
        Y_curr = _safe_logsumexp(Y_arg, tau)

        M_prev = M_curr
        X_prev = X_curr
        Y_prev = Y_curr

    final_stack = torch.stack([
        M_prev[:, Ly], X_prev[:, Ly], Y_prev[:, Ly],
    ], dim=-1)
    return _safe_logsumexp(final_stack, tau)


# ====================================================================== #
# Hard NW + traceback (for diagnostics).                                 #
# ====================================================================== #
def hard_nw_align(
    similarity: torch.Tensor,
    gap_open: float = 4.0,
    gap_extend: float = 1.0,
) -> Tuple[torch.Tensor, List[List[Tuple[int, int]]]]:
    """
    Hard global NW with affine gap and traceback.

    Operates per batch element (B is small in diagnostics: ~24 calls
    per epoch is fine on CPU).

    Args:
        similarity: (B, Lx, Ly) per-cell match scores. Detached / no
            grad expected.
        gap_open / gap_extend: absolute penalties.

    Returns:
        scores: (B,) hard NW scores (max likelihood path score).
        ops_per_batch: list of length B; each entry is a list of (op, _)
            tuples representing the alignment from start to end. op in:
              * 0 (M): consume one symbol from x AND one from y (match)
              * 1 (X): consume one symbol from x (gap in y)
              * 2 (Y): consume one symbol from y (gap in x)
            The second element of each tuple is currently always 0
            (placeholder for future per-op metadata).
    """
    if similarity.ndim != 3:
        raise ValueError(
            f"similarity must be 3D (B, Lx, Ly); got {similarity.shape}"
        )
    sim_cpu = similarity.detach().cpu().numpy()
    B, Lx, Ly = sim_cpu.shape
    go = -float(gap_open)
    ge = -float(gap_extend)

    import numpy as np

    scores_out = []
    ops_out: List[List[Tuple[int, int]]] = []

    for b in range(B):
        s = sim_cpu[b]                                # (Lx, Ly)

        # DP matrices (hard max) of size (Lx+1, Ly+1).
        M = np.full((Lx + 1, Ly + 1), NEG_INF, dtype=np.float64)
        X = np.full((Lx + 1, Ly + 1), NEG_INF, dtype=np.float64)
        Y = np.full((Lx + 1, Ly + 1), NEG_INF, dtype=np.float64)
        # Backpointers: which previous state each cell came from.
        bp_M = np.zeros((Lx + 1, Ly + 1), dtype=np.int8)
        bp_X = np.zeros((Lx + 1, Ly + 1), dtype=np.int8)
        bp_Y = np.zeros((Lx + 1, Ly + 1), dtype=np.int8)

        M[0, 0] = 0.0
        for j in range(1, Ly + 1):
            Y[0, j] = go + (j - 1) * ge
            bp_Y[0, j] = _Y if j > 1 else _M
        for i in range(1, Lx + 1):
            X[i, 0] = go + (i - 1) * ge
            bp_X[i, 0] = _X if i > 1 else _M

        for i in range(1, Lx + 1):
            for j in range(1, Ly + 1):
                # M update: came from (i-1, j-1) in any state.
                cands_m = (M[i - 1, j - 1], X[i - 1, j - 1], Y[i - 1, j - 1])
                k = int(np.argmax(cands_m))
                M[i, j] = s[i - 1, j - 1] + cands_m[k]
                bp_M[i, j] = k

                # X update: gap in y; came from (i-1, j) in M or X.
                cands_x = (M[i - 1, j] + go, X[i - 1, j] + ge)
                k = int(np.argmax(cands_x))
                X[i, j] = cands_x[k]
                bp_X[i, j] = _M if k == 0 else _X

                # Y update: gap in x; came from (i, j-1) in M or Y.
                cands_y = (M[i, j - 1] + go, Y[i, j - 1] + ge)
                k = int(np.argmax(cands_y))
                Y[i, j] = cands_y[k]
                bp_Y[i, j] = _M if k == 0 else _Y

        finals = (M[Lx, Ly], X[Lx, Ly], Y[Lx, Ly])
        state = int(np.argmax(finals))
        score = float(finals[state])

        # Traceback.
        i, j = Lx, Ly
        ops_rev: List[Tuple[int, int]] = []
        while i > 0 or j > 0:
            if state == _M:
                ops_rev.append((_M, 0))
                prev = int(bp_M[i, j])
                i -= 1
                j -= 1
                state = prev
            elif state == _X:
                ops_rev.append((_X, 0))
                prev = int(bp_X[i, j])
                i -= 1
                state = prev
            else:  # _Y
                ops_rev.append((_Y, 0))
                prev = int(bp_Y[i, j])
                j -= 1
                state = prev
            if i < 0 or j < 0:
                break

        ops_out.append(list(reversed(ops_rev)))
        scores_out.append(score)

    return torch.tensor(scores_out, dtype=similarity.dtype), ops_out


def reconstruct_aligned_pair(
    seq_x: str,
    seq_y: str,
    ops: List[Tuple[int, int]],
    gap_char: str = "-",
) -> Tuple[str, str]:
    """
    Apply a traceback (list of M/X/Y operations) to two raw sequences
    and return the gapped aligned strings.

    Args:
        seq_x, seq_y: raw (un-gapped) nucleotide / amino-acid strings.
        ops: list of (op, _) tuples from `hard_nw_align`.
        gap_char: character used for gap insertions.

    Returns:
        (aligned_x, aligned_y): two equal-length strings with `gap_char`
        inserted as appropriate.
    """
    out_x: List[str] = []
    out_y: List[str] = []
    ix = iy = 0
    for op, _ in ops:
        if op == _M:
            out_x.append(seq_x[ix] if ix < len(seq_x) else gap_char)
            out_y.append(seq_y[iy] if iy < len(seq_y) else gap_char)
            ix += 1
            iy += 1
        elif op == _X:
            out_x.append(seq_x[ix] if ix < len(seq_x) else gap_char)
            out_y.append(gap_char)
            ix += 1
        else:  # _Y
            out_x.append(gap_char)
            out_y.append(seq_y[iy] if iy < len(seq_y) else gap_char)
            iy += 1
    return "".join(out_x), "".join(out_y)


class SoftNW(nn.Module):
    """nn.Module wrapping soft_nw_score with optional learnable tau."""

    def __init__(
        self,
        tau_init: float = 1.0,
        learnable_tau: bool = False,
        gap_open: float = 4.0,
        gap_extend: float = 1.0,
        tau_min: float = 0.1,
    ):
        super().__init__()
        if learnable_tau:
            self._log_tau = nn.Parameter(
                torch.tensor(float(tau_init)).log()
            )
        else:
            self.register_buffer(
                "_tau_fixed", torch.tensor(float(tau_init))
            )
            self._log_tau = None
        self.register_buffer("gap_open", torch.tensor(float(gap_open)))
        self.register_buffer("gap_extend", torch.tensor(float(gap_extend)))
        self.tau_min = float(tau_min)

    @property
    def tau(self) -> torch.Tensor:
        if self._log_tau is not None:
            raw = self._log_tau.exp()
            return torch.clamp(raw, min=self.tau_min)
        return self._tau_fixed  # type: ignore[attr-defined]

    def set_tau(self, value: float) -> None:
        if self._log_tau is not None:
            raise RuntimeError(
                "Cannot set_tau on a learnable SoftNW. Use an optimizer."
            )
        self._tau_fixed.fill_(float(max(value, self.tau_min)))  # type: ignore[attr-defined]

    def forward(self, similarity: torch.Tensor) -> torch.Tensor:
        return soft_nw_score(
            similarity,
            tau=self.tau,
            gap_open=float(self.gap_open.item()),
            gap_extend=float(self.gap_extend.item()),
        )