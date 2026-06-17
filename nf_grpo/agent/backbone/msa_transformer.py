"""
MSA Transformer Backbone.

A transformer encoder operating on 2D MSA inputs, inspired by
Rao et al. 2021 ("MSA Transformer", ICML 2021).

Key architectural choices
-------------------------
* Axial attention: attention is factorized into row-wise and column-wise
  passes to avoid the O(M^2 L^2) cost of full attention on MSA grids.
* Tied row attention: the attention map is shared across all rows of the
  MSA by summing the pre-softmax logits `Q_m K_m^T / sqrt(M*d)` over all
  rows m. This reduces memory to O(L^2) and injects the biological prior
  that homologous sequences share structural constraints.
* Pre-norm architecture: LayerNorm is applied BEFORE each sub-layer
  (attention / FFN), with residual connections after. This is the modern
  and more stable variant versus the post-norm Transformer.
* Additive position embeddings: separate learned embeddings for column
  position (location in the alignment) and row position (sequence
  identity in the MSA).

The backbone implements the `IMSABackbone` interface from `ppo_grpo`,
so it is a drop-in replacement for `RobustBackbone` and can be combined
with any existing Actor/Adapter in the project.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ppo_grpo.agent.interfaces import IMSABackbone


# A large (but finite) negative number for additive attention masking.
# Using -1e9 instead of -inf avoids NaNs in float16/bfloat16 softmax.
_ATTN_NEG_INF: float = -1.0e9


# --------------------------------------------------------------------- #
# Sub-module: Tied Row Attention                                        #
# --------------------------------------------------------------------- #
class TiedRowAttention(nn.Module):
    """
    Multi-head row attention with tied attention maps across rows.

    For an input of shape (B, R, L, D), this module:
      1. Projects to queries Q, keys K, values V of shape (B, R, L, D).
      2. Reshapes to multi-head: (B, R, H, L, d_head) with d_head = D/H.
      3. Computes attention logits per head as the SUM across rows:
             logits_h = sum_{m=1..R} Q_{m,h} K_{m,h}^T / sqrt(R * d_head)
         producing a single map of shape (B, H, L, L).
      4. Softmax -> attention weights `A` of shape (B, H, L, L).
      5. Applies the SAME map to every row's V:
             Out_{m,h} = A @ V_{m,h}
         and projects back to (B, R, L, D).

    Padding
    -------
    Positions flagged as padding in `attention_mask` (shape (B, R, L),
    True = valid, False = padding) are made "invisible" as KEYS by adding
    a large negative value to the corresponding column of the attention
    logits. They still receive a (garbage) output value, which is fine
    because the subsequent layers will ignore them via the same mask.

    Memory footprint
    ----------------
    O(B * H * L * L) for the tied attention map, independent of R,
    vs O(B * R * H * L * L) for untied row attention. For small L this
    makes little difference; for large L and large R it is essential.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Fused QKV projection: one matmul instead of three.
        self.to_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.to_out = nn.Linear(d_model, d_model, bias=True)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, R, L, D) input features.
            attention_mask: (B, R, L) bool, True = valid.

        Returns:
            (B, R, L, D) output features.
        """
        B, R, L, D = x.shape
        H, dh = self.n_heads, self.d_head

        # (B, R, L, 3D) -> split into Q, K, V each (B, R, L, D)
        qkv = self.to_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape to multi-head: (B, R, L, D) -> (B, R, H, L, dh)
        q = q.view(B, R, L, H, dh).permute(0, 1, 3, 2, 4)
        k = k.view(B, R, L, H, dh).permute(0, 1, 3, 2, 4)
        v = v.view(B, R, L, H, dh).permute(0, 1, 3, 2, 4)

        # Per-row attention logits: (B, R, H, L, L)
        # logit[b,r,h,i,j] = <q[b,r,h,i,:], k[b,r,h,j,:]>
        logits = torch.matmul(q, k.transpose(-2, -1))

        # Tied logits: sum over rows and normalize by sqrt(R * d_head).
        # Shape: (B, H, L, L).
        tied_logits = logits.sum(dim=1) / math.sqrt(R * dh)

        # Apply KEY-side padding mask: columns of the attention matrix
        # corresponding to padded positions get -inf. Since the tied map
        # is shared across rows, we must combine the row masks somehow.
        # A key at column (r, j) is considered "valid" if AT LEAST ONE
        # row has position j valid. Using `any` here is the natural choice
        # because if any sequence has information at column j, that column
        # carries useful content for the shared attention map.
        if attention_mask is not None:
            # attention_mask: (B, R, L) -> any over rows -> (B, L)
            col_valid = attention_mask.any(dim=1)       # (B, L)
            # Build additive mask: (B, 1, 1, L), broadcastable to logits.
            key_mask = (~col_valid).view(B, 1, 1, L)
            tied_logits = tied_logits.masked_fill(key_mask, _ATTN_NEG_INF)

        attn_weights = F.softmax(tied_logits, dim=-1)       # (B, H, L, L)
        attn_weights = self.attn_dropout(attn_weights)

        # Apply the shared attention map to every row's V.
        # attn_weights: (B, H, L, L) -> unsqueeze to (B, 1, H, L, L)
        # v:            (B, R, H, L, dh)
        # out:          (B, R, H, L, dh)
        out = torch.matmul(attn_weights.unsqueeze(1), v)

        # Merge heads back: (B, R, H, L, dh) -> (B, R, L, D)
        out = out.permute(0, 1, 3, 2, 4).contiguous().view(B, R, L, D)
        return self.to_out(out)


# --------------------------------------------------------------------- #
# Sub-module: Column Attention                                          #
# --------------------------------------------------------------------- #
class ColumnAttention(nn.Module):
    """
    Multi-head attention along the ROW axis, independently per column.

    For each column i, we run standard self-attention over the R sequences
    at that column. This is the axial counterpart to row attention.

    Cost: O(L * R^2) per head, which is cheap because R is small (typically
    3-12 in our setting).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.to_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.to_out = nn.Linear(d_model, d_model, bias=True)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, R, L, D)
            attention_mask: (B, R, L) bool, True = valid.

        Returns:
            (B, R, L, D)
        """
        B, R, L, D = x.shape
        H, dh = self.n_heads, self.d_head

        qkv = self.to_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Transpose so that R becomes the attention dimension.
        # (B, R, L, D) -> (B, L, R, D) -> (B, L, H, R, dh)
        q = q.transpose(1, 2).contiguous().view(B, L, R, H, dh).permute(0, 1, 3, 2, 4)
        k = k.transpose(1, 2).contiguous().view(B, L, R, H, dh).permute(0, 1, 3, 2, 4)
        v = v.transpose(1, 2).contiguous().view(B, L, R, H, dh).permute(0, 1, 3, 2, 4)

        # Standard scaled dot-product per column.
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)
        # logits: (B, L, H, R, R)

        if attention_mask is not None:
            # attention_mask: (B, R, L) -> transpose to (B, L, R),
            # then shape into key-side mask: (B, L, 1, 1, R).
            col_mask = attention_mask.transpose(1, 2)         # (B, L, R)
            key_mask = (~col_mask).view(B, L, 1, 1, R)
            logits = logits.masked_fill(key_mask, _ATTN_NEG_INF)

        attn_weights = F.softmax(logits, dim=-1)             # (B, L, H, R, R)
        attn_weights = self.attn_dropout(attn_weights)

        # Apply attention: (B, L, H, R, R) @ (B, L, H, R, dh) -> (B, L, H, R, dh)
        out = torch.matmul(attn_weights, v)

        # Merge heads & restore (B, R, L, D).
        out = out.permute(0, 1, 3, 2, 4).contiguous().view(B, L, R, D)
        out = out.transpose(1, 2).contiguous()               # (B, R, L, D)
        return self.to_out(out)


# --------------------------------------------------------------------- #
# Sub-module: Feed Forward                                              #
# --------------------------------------------------------------------- #
class FeedForward(nn.Module):
    """Position-wise 2-layer MLP with GELU, standard transformer FFN."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------- #
# Block: one MSA Transformer layer                                      #
# --------------------------------------------------------------------- #
class MSATransformerBlock(nn.Module):
    """
    A single MSA Transformer block: pre-norm residual sub-layers for
    tied row attention, column attention, and feed forward.

        x = x + TiedRowAttn(LN(x))
        x = x + ColAttn(LN(x))
        x = x + FFN(LN(x))
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_row = nn.LayerNorm(d_model)
        self.row_attn = TiedRowAttention(d_model, n_heads, dropout)

        self.norm_col = nn.LayerNorm(d_model)
        self.col_attn = ColumnAttention(d_model, n_heads, dropout)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.resid_dropout(
            self.row_attn(self.norm_row(x), attention_mask)
        )
        x = x + self.resid_dropout(
            self.col_attn(self.norm_col(x), attention_mask)
        )
        x = x + self.resid_dropout(self.ffn(self.norm_ffn(x)))
        return x


# --------------------------------------------------------------------- #
# Backbone: stack of MSA Transformer blocks                             #
# --------------------------------------------------------------------- #
class MSATransformerBackbone(IMSABackbone):
    """
    MSA-Transformer-inspired backbone for discrete nucleotide alignments.

    Args:
        num_rows: Maximum number of sequences in an MSA sub-board.
            Used to size the row position embedding.
        vocab_size: Size of the nucleotide vocabulary (incl. padding, gap).
        max_len: Maximum column length. Used to size the column position
            embedding. Must be >= the longest L seen at runtime.
        d_model: Hidden dimension.
        n_layers: Number of MSATransformerBlock layers.
        n_heads: Number of attention heads.
        d_ff: Feed-forward inner dimension. Defaults to 4 * d_model.
        dropout: Dropout probability applied in attention, FFN, and
            residual streams.
        padding_idx: Index of the padding token in the vocabulary.

    Shape conventions:
        input  x:    (Batch, Rows, Len)          long
        input mask:  (Batch, Rows, Len)          bool, True = valid
        output:      (Batch, Rows, Len, d_model) float
    """

    def __init__(
        self,
        num_rows: int,
        vocab_size: int,
        max_len: int,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int | None = None,
        dropout: float = 0.1,
        padding_idx: int = 0,
    ):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model

        self._output_dim = d_model
        self.num_rows = num_rows
        self.max_len = max_len
        self.padding_idx = padding_idx

        # Token embedding: padding index is zeroed out by PyTorch.
        self.token_embedding = nn.Embedding(
            vocab_size, d_model, padding_idx=padding_idx
        )
        # Learned position embeddings for columns and rows.
        self.col_position_embedding = nn.Embedding(max_len, d_model)
        self.row_position_embedding = nn.Embedding(num_rows, d_model)

        self.input_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            MSATransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        self._reset_parameters()

    # ------------------------------------------------------------------ #
    # Public contract                                                     #
    # ------------------------------------------------------------------ #
    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, R, L) long tensor of token indices.
            mask: (B, R, L) bool tensor, True = valid, False = padding.
                If None, a mask is inferred from `x != padding_idx`.

        Returns:
            (B, R, L, d_model) float features.
        """
        if x.dim() != 3:
            raise ValueError(
                f"Expected x of shape (B, R, L), got {tuple(x.shape)}"
            )
        B, R, L = x.shape
        if R > self.num_rows:
            raise ValueError(
                f"Input has {R} rows but backbone was built for "
                f"num_rows={self.num_rows}"
            )
        if L > self.max_len:
            raise ValueError(
                f"Input length {L} exceeds max_len={self.max_len}"
            )

        if mask is None:
            mask = x != self.padding_idx

        # Token + position embeddings.
        tok = self.token_embedding(x)                         # (B, R, L, D)

        col_ids = torch.arange(L, device=x.device)            # (L,)
        col_emb = self.col_position_embedding(col_ids)        # (L, D)
        col_emb = col_emb.view(1, 1, L, -1)                   # broadcastable

        row_ids = torch.arange(R, device=x.device)            # (R,)
        row_emb = self.row_position_embedding(row_ids)        # (R, D)
        row_emb = row_emb.view(1, R, 1, -1)                   # broadcastable

        h = tok + col_emb + row_emb
        h = self.input_dropout(h)

        for layer in self.layers:
            h = layer(h, attention_mask=mask)

        h = self.final_norm(h)
        return h

    # ------------------------------------------------------------------ #
    # Future: pretrained encoder loading                                  #
    # ------------------------------------------------------------------ #
    def load_pretrained_encoder(self, path: str, strict: bool = True) -> None:
        """
        Load pretrained weights (e.g., from a Phase-2 MLM pre-training run)
        into this backbone. Strict=True fails on shape/key mismatches.

        This is a convenience wrapper around `load_state_dict` that also
        works when the pretrained checkpoint was saved via a different
        top-level module (e.g., `pretrainer.backbone.state_dict()`).
        """
        state_dict = torch.load(path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        # Strip common prefixes if present.
        cleaned = {
            k.removeprefix("backbone.").removeprefix("module."): v
            for k, v in state_dict.items()
        }
        self.load_state_dict(cleaned, strict=strict)

    # ------------------------------------------------------------------ #
    # Internal                                                            #
    # ------------------------------------------------------------------ #
    def _reset_parameters(self) -> None:
        """
        Small-variance initialization for embeddings and linear layers.
        Keeps the initial logits close to uniform, avoiding early layer
        saturation and making the softmax well-conditioned at step 0.
        """
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        # Keep padding row at zero (paranoia: nn.Embedding does this, but
        # torch sometimes re-randomizes on certain backends).
        with torch.no_grad():
            self.token_embedding.weight[self.padding_idx].zero_()

        nn.init.normal_(self.col_position_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.row_position_embedding.weight, mean=0.0, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)