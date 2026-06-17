"""
Factory utilities for assembling the nf_grpo agent pipeline.

The factory keeps the "wiring" of backbone + actor + adapter + agent in
one place, so trainers and evaluation scripts don't duplicate it. It
also makes integration tests trivially readable.

Usage
-----
From a training script:

    from nf_grpo.agent.factory import build_grpo_agent
    agent = build_grpo_agent(config, device='cuda')

From a test or one-off experiment:

    agent = build_grpo_agent(
        config,
        device='cpu',
        d_model=64,        # override defaults
        n_layers=2,
    )

Returns
-------
Always a `ppo_grpo.agent.grpo_agent.GRPO_Agent`, already on the right
device. This keeps compatibility with any existing trainer that consumes
that type.
"""
from __future__ import annotations

from typing import Any

import torch

from ppo_grpo.agent.grpo_agent import GRPO_Agent

from nf_grpo.agent.actor.categorical_actor import CategoricalMSA_Actor
from nf_grpo.agent.backbone.msa_transformer import MSATransformerBackbone
from nf_grpo.agent.output_adapter.categorical import CategoricalGapAdapter


def build_grpo_agent(
    config: Any,
    device: str | torch.device = "cpu",
    *,
    # Optional overrides. If None, values are read from `config`.
    num_rows: int | None = None,
    max_len: int | None = None,
    vocab_size: int | None = None,
    max_gaps: int | None = None,
    d_model: int = 128,
    n_layers: int = 3,
    n_heads: int = 4,
    d_ff: int | None = None,
    dropout: float = 0.1,
    padding_idx: int | None = None,
    lr: float = 1e-4,
) -> GRPO_Agent:
    """
    Build a fully wired GRPO_Agent with the nf_grpo architecture.

    Args:
        config: The project config module (expected to expose
            AGENT_WINDOW_ROW, AGENT_WINDOW_COLUMN, VOCAB_SIZE,
            MAX_GAPS_PER_POS, PADDING_TOKEN). Only the fields that are
            not overridden by kwargs are read from it.
        device: Target device for the agent's parameters.
        num_rows: Override for `config.AGENT_WINDOW_ROW`.
        max_len: Override for `config.AGENT_WINDOW_COLUMN`. We add a small
            safety margin (+16) to `max_len` of the position embedding so
            that slightly longer inputs don't crash.
        vocab_size: Override for `config.VOCAB_SIZE`. A +1 safety pad is
            added for robust indexing (matches the RobustBackbone style).
        max_gaps: Override for `config.MAX_GAPS_PER_POS`.
        d_model, n_layers, n_heads, d_ff, dropout: Backbone hyperparams.
        padding_idx: Override for `config.PADDING_TOKEN`.
        lr: Learning rate for the agent's optimizer.

    Returns:
        A `GRPO_Agent` with the full backbone+actor+adapter stack,
        already moved to `device` and ready for inference or training.
    """
    # Resolve with overrides first, falling back to config.
    num_rows = num_rows if num_rows is not None else config.AGENT_WINDOW_ROW
    max_len = max_len if max_len is not None else config.AGENT_WINDOW_COLUMN
    vocab_size = vocab_size if vocab_size is not None else config.VOCAB_SIZE
    max_gaps = max_gaps if max_gaps is not None else config.MAX_GAPS_PER_POS
    padding_idx = (
        padding_idx if padding_idx is not None
        else getattr(config, "PADDING_TOKEN", 0)
    )

    # Safety margin on the column position embedding: the preprocessor
    # may produce sequences slightly longer than AGENT_WINDOW_COLUMN in
    # GA contexts (re-alignment can shrink/grow the board). +16 is a
    # generous buffer that costs <4KB of memory for d_model=128.
    max_len_buffered = max_len + 16

    # Safety margin on the vocab: the config VOCAB_SIZE is already
    # vocab-inclusive, but +1 matches the pattern in RobustBackbone that
    # tolerates an accidental off-by-one in tokenization.
    vocab_size_buffered = vocab_size + 1

    # Build the backbone.
    backbone = MSATransformerBackbone(
        num_rows=num_rows,
        vocab_size=vocab_size_buffered,
        max_len=max_len_buffered,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=dropout,
        padding_idx=padding_idx,
    )

    # Build the adapter.
    adapter = CategoricalGapAdapter(max_gaps=max_gaps)

    # Wire the actor. Use our Categorical-aware subclass so that
    # deterministic=True returns the mode (argmax) instead of NaN
    # (which is what Categorical.mean returns in PyTorch).
    actor = CategoricalMSA_Actor(backbone, adapter)

    # Wrap in the GRPO_Agent and move to device.
    agent = GRPO_Agent(actor, lr=lr, device=device)
    return agent