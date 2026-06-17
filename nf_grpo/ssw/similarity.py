"""
Similarity module for the soft Smith-Waterman pipeline.

Two regimes are supported:

* `cosine=True` (default, RECOMMENDED):
    sim[b, i, j] = softplus(scale) * cos(proj(x_i), proj(y_j)) + bias_term
  where:
    - cos is the cosine similarity (so the raw value is in [-1, 1]),
    - scale is squashed through softplus to stay positive but learnable,
    - bias_term is OFF by default (`use_bias=False`); when on, a small
      weight_decay should be applied to it externally.
  This guarantees |sim| <= softplus(scale) (+ |bias|), so the soft-NW
  score cannot be inflated by simply blowing up `scale` or `bias`.
  Without this, the SSW objective is reward-hackable: the optimizer
  drives bias -> +inf because that strictly increases SP score.

* `cosine=False` (legacy, Petti et al. 2023 formulation):
    sim[b, i, j] = scale * (proj(x_i) . proj(y_j)) / sqrt(d_proj) + bias
  Kept only for backward compatibility with existing tests / ablations.

Shapes
------
Input:  emb_x  (B, Lx, d_in),  emb_y  (B, Ly, d_in)
Output: sim    (B, Lx, Ly)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimilarityModule(nn.Module):
    """
    Pairwise similarity.

    Args:
        d_in: dim of input embeddings.
        d_proj: dim after projection. Default = d_in.
        init_scale: initial value of the learnable `scale`.
        init_bias: initial value of the learnable `bias`.
        cosine: if True, use cosine similarity + softplus(scale); the
            output is bounded. RECOMMENDED for SSW training to prevent
            reward hacking.
        use_bias: only used when cosine=True. If False, the bias
            parameter is registered but multiplied by 0 in the forward
            (so it does not contribute and cannot be exploited). Set to
            True only if you really need a global shift; in that case,
            apply weight_decay to `bias` externally.
    """

    def __init__(
        self,
        d_in: int,
        d_proj: int | None = None,
        init_scale: float = 4.0,
        init_bias: float = 0.0,
        cosine: bool = True,
        use_bias: bool = False,
    ):
        super().__init__()
        if d_in <= 0:
            raise ValueError(f"d_in must be positive; got {d_in}")
        self.d_in = int(d_in)
        self.d_proj = int(d_proj) if d_proj is not None else self.d_in
        if self.d_proj <= 0:
            raise ValueError(f"d_proj must be positive; got {self.d_proj}")

        self.cosine = bool(cosine)
        self.use_bias = bool(use_bias)

        # Linear projection, shared between x and y.
        self.proj = nn.Linear(self.d_in, self.d_proj, bias=False)
        nn.init.orthogonal_(self.proj.weight)

        # Learnable calibration parameters.
        # In cosine mode `scale` is the pre-softplus raw value; we
        # initialize so that softplus(raw_scale) ~= init_scale.
        if self.cosine:
            init_raw_scale = math.log(math.expm1(max(init_scale, 1e-3)))
            self.scale = nn.Parameter(torch.tensor(float(init_raw_scale)))
        else:
            self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.bias = nn.Parameter(torch.tensor(float(init_bias)))

        # Buffer used only in legacy mode.
        self.register_buffer(
            "_inv_sqrt_dproj",
            torch.tensor(1.0 / math.sqrt(self.d_proj)),
        )

    # ------------------------------------------------------------------ #
    @property
    def effective_scale(self) -> torch.Tensor:
        """Returns the actual multiplier applied to the inner product."""
        if self.cosine:
            return F.softplus(self.scale)
        return self.scale

    # ------------------------------------------------------------------ #
    def forward(
        self,
        emb_x: torch.Tensor,
        emb_y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            emb_x: (B, Lx, d_in)
            emb_y: (B, Ly, d_in)
        Returns:
            (B, Lx, Ly) similarity matrix.
        """
        if emb_x.dim() != 3 or emb_y.dim() != 3:
            raise ValueError(
                f"Expected 3D inputs (B, L, d); got "
                f"emb_x={emb_x.shape}, emb_y={emb_y.shape}"
            )
        if emb_x.shape[0] != emb_y.shape[0]:
            raise ValueError(
                f"Batch mismatch: {emb_x.shape[0]} vs {emb_y.shape[0]}"
            )
        if emb_x.shape[2] != self.d_in or emb_y.shape[2] != self.d_in:
            raise ValueError(
                f"Embedding dim mismatch: expected {self.d_in}, got "
                f"x={emb_x.shape[2]}, y={emb_y.shape[2]}"
            )

        px = self.proj(emb_x)                    # (B, Lx, d_proj)
        py = self.proj(emb_y)                    # (B, Ly, d_proj)

        if self.cosine:
            # Anti-anisotropy: subtract the per-board mean so cosine
            # measures DIFFERENCES from the average direction, not the
            # absolute direction (which is collapsed onto a narrow cone).
            px = px - px.mean(dim=1, keepdim=True)  # (B, 1, d_proj)
            py = py - py.mean(dim=1, keepdim=True)
            px = F.normalize(px, dim=-1, eps=1e-8)
            py = F.normalize(py, dim=-1, eps=1e-8)
            raw = torch.matmul(px, py.transpose(-1, -2))
            sim = F.softplus(self.scale) * raw
            if self.use_bias:
                sim = sim + self.bias
            return sim

        # Legacy scaled-dot-product path.
        raw = torch.matmul(px, py.transpose(-1, -2))
        sim = raw * self._inv_sqrt_dproj
        sim = self.scale * sim + self.bias
        return sim