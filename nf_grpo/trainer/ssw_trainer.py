"""
End-to-end trainer for the soft Smith-Waterman MSA pipeline.

Optimizes backbone + aggregator jointly to maximize the soft SP
alignment score. Replaces GRPO / policy-gradient entirely: the loss
is a smooth function of all parameters, so standard supervised-style
gradient descent works.

Training pipeline
-----------------

    batch  (B, R, L)  --preprocessor-->  (B, R, L) sanitized
                      --backbone-------> (B, R, L, d) embeddings
                      --aggregator-----> (B,) SP score
                      --loss = -mean----> scalar
                      --backward------->
                      --optimizer.step->

Temperature annealing
---------------------
The aggregator's soft-NW temperature `tau` is annealed each epoch
following an exponential schedule:

    tau = tau_end * (tau_start / tau_end) ** (1 - epoch / max_epoch)

Early epochs run with high tau (smooth, easy gradient). Late epochs
run with low tau (sharp, close to hard NW).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class SSWConfig:
    """Hyperparameters for the SSW trainer."""
    lr: float = 1e-4
    grad_clip_norm: float = 1.0
    weight_decay: float = 0.0
    tau_start: float = 3.0
    tau_end: float = 0.3
    contrastive_margin: float = 10.0


def anneal_tau_exponential(
    epoch: int,
    max_epoch: int,
    tau_start: float,
    tau_end: float,
) -> float:
    """
    Compute the temperature for a given epoch.

    At epoch=0, returns tau_start; at epoch=max_epoch-1, approximately
    tau_end. The formula is
        tau = tau_end * (tau_start / tau_end) ** (1 - epoch / max_epoch)

    Args:
        epoch: zero-based current epoch.
        max_epoch: total number of epochs.
        tau_start: temperature at epoch 0.
        tau_end: target temperature at epoch max_epoch.

    Returns:
        Annealed temperature.
    """
    if max_epoch <= 1:
        return tau_start
    if tau_start <= 0 or tau_end <= 0:
        raise ValueError("tau_start and tau_end must be positive")
    frac = float(epoch) / float(max_epoch)
    frac = max(0.0, min(1.0, frac))
    return tau_end * (tau_start / tau_end) ** (1.0 - frac)


class SSWTrainer:
    """
    End-to-end trainer for backbone + SSW aggregator.

    Usage:
        trainer = SSWTrainer(
            backbone=backbone,
            aggregator=aggregator,
            config=SSWConfig(lr=1e-4, tau_start=3.0, tau_end=0.3),
            device="cuda",
        )
        trainer.set_epoch(0, max_epoch=20)
        metrics = trainer.train_step(state_tensor)

    The trainer owns its own optimizer. Both the backbone and the
    aggregator are optimized jointly.
    """

    def __init__(
        self,
        backbone: nn.Module,
        aggregator: nn.Module,
        config: SSWConfig | None = None,
        device: torch.device | str = "cpu",
    ):
        self.backbone = backbone
        self.aggregator = aggregator
        self.config = config or SSWConfig()
        self.device = torch.device(device)

        self.backbone.to(self.device)
        self.aggregator.to(self.device)

        # Single optimizer for both modules.
        params = list(self.backbone.parameters()) + list(
            self.aggregator.parameters()
        )
        self.optimizer = torch.optim.AdamW(
            params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        # Current tau (updated by set_epoch).
        self._current_tau = float(self.config.tau_start)

    # ------------------------------------------------------------------ #
    # Annealing                                                           #
    # ------------------------------------------------------------------ #
    def set_epoch(self, epoch: int, max_epoch: int) -> float:
        """Update the internal tau based on the annealing schedule."""
        self._current_tau = anneal_tau_exponential(
            epoch=epoch,
            max_epoch=max_epoch,
            tau_start=self.config.tau_start,
            tau_end=self.config.tau_end,
        )
        return self._current_tau

    @property
    def current_tau(self) -> float:
        return self._current_tau

    # ------------------------------------------------------------------ #
    # Training step                                                       #
    # ------------------------------------------------------------------ #
    def train_step(self, state: torch.Tensor) -> dict[str, float]:
        """
        One forward-backward pass with a CONTRASTIVE objective.

        For each board in the batch we build a "negative" board by
        replacing row 0 with row 0 from a different board (cyclic shift,
        so it is well-defined even when B=1). The loss is a margin loss:

            L = mean( relu(margin - (sp_pos - sp_neg)) )

        This makes the SP score NON-INFLATABLE: any constant shift to
        similarity (via scale or bias drift) cancels out in the
        difference sp_pos - sp_neg, so the optimizer is forced to learn
        embeddings that score homologous triplets HIGHER than chimeric
        ones, instead of just maximizing absolute SP.

        Args:
            state: (B, R, L) LongTensor of integer nucleotides.

        Returns:
            metrics dict: loss, avg_score (= sp_pos), sp_neg, gap, tau,
            grad_norm, min_score, max_score (kept for log compat).
        """
        state = state.to(self.device)
        B, R, L = state.shape

        # Margin: in units of soft-SP. Read from config if present,
        # else default 10.0 (~ 2-3 matches at gap_open=4).
        margin = float(getattr(self.config, "contrastive_margin", 10.0))

        # ---- Positive: real triplet. ----
        emb_pos = self.backbone(state)  # (B, R, L, d)
        sp_pos = self.aggregator(emb_pos, tau=self._current_tau)  # (B,)

        # ---- Negative: row 0 replaced by row 0 of a different board. ----
        # Cyclic shift guarantees perm[i] != i for all i (when B > 1).
        if B > 1:
            perm = (torch.arange(B, device=state.device) + 1) % B
        else:
            # Degenerate batch: fall back to plain SP-max so we still
            # get a gradient; this should not happen in practice.
            perm = torch.arange(B, device=state.device)

        state_neg = state.clone()
        state_neg[:, 0] = state[perm, 0]
        emb_neg = self.backbone(state_neg)
        sp_neg = self.aggregator(emb_neg, tau=self._current_tau)  # (B,)

        gap_score = sp_pos - sp_neg  # (B,)
        if B > 1:
            loss = torch.relu(margin - gap_score).mean()
        else:
            loss = -sp_pos.mean()

        # ---- Backward + step. ----
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Only clip params that actually receive gradients (backbone may
        # be frozen).
        trainable = [
            p for p in (
                    list(self.backbone.parameters())
                    + list(self.aggregator.parameters())
            )
            if p.requires_grad
        ]
        total_norm = torch.nn.utils.clip_grad_norm_(
            trainable, max_norm=self.config.grad_clip_norm,
        )
        self.optimizer.step()

        return {
            "loss": float(loss.item()),
            "avg_score": float(sp_pos.mean().item()),  # = sp_pos
            "min_score": float(sp_pos.min().item()),
            "max_score": float(sp_pos.max().item()),
            "sp_neg": float(sp_neg.mean().item()),
            "gap": float(gap_score.mean().item()),
            "tau": float(self._current_tau),
            "grad_norm": float(total_norm.item()),
        }

    # ------------------------------------------------------------------ #
    # Evaluation                                                          #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def evaluate(
        self,
        state: torch.Tensor,
        tau: float | None = None,
    ) -> dict[str, float]:
        """
        Evaluate the current model on a batch without updating weights.

        Args:
            state: (B, R, L) LongTensor.
            tau: optional override for the temperature. If None, uses
                the current (possibly annealed) training tau. Pass a
                small value (e.g. 0.1) to approximate the hard-NW score.

        Returns:
            metrics dict.
        """
        state = state.to(self.device)
        use_tau = float(tau) if tau is not None else self._current_tau

        embeddings = self.backbone(state)
        sp_score = self.aggregator(embeddings, tau=use_tau)

        return {
            "avg_score": float(sp_score.mean().item()),
            "min_score": float(sp_score.min().item()),
            "max_score": float(sp_score.max().item()),
            "tau": use_tau,
        }