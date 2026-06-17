"""
Actor specialization for Categorical distributions.

The stock `MSA_Actor` from `ppo_grpo` implements deterministic action
selection as `dist.mean`, which works for continuous distributions
(Gaussian: .mean == mu) but is broken for `torch.distributions.Categorical`
because PyTorch deliberately returns NaN for `Categorical.mean` (the
arithmetic mean of class indices is not a meaningful quantity).

This subclass overrides `get_action` to use `dist.mode` instead, which
for a Categorical returns the most probable class (the argmax of the
probability vector). This is the semantically correct notion of
"deterministic action" for a discrete distribution.

All other functionality is inherited from `MSA_Actor`, so training loops
and save/load remain fully compatible.
"""
from __future__ import annotations

import torch

from ppo_grpo.agent.actor.mlp import MSA_Actor


class CategoricalMSA_Actor(MSA_Actor):
    """
    MSA_Actor variant that picks the mode (argmax) in deterministic mode.

    Behavior:
        * deterministic=True  -> dist.mode (argmax of probabilities)
        * deterministic=False -> dist.sample() (same as base class)

    Shape and dtype contract is preserved: outputs are always long
    integers of shape (Batch, Rows, Len).
    """

    def get_action(
        self,
        state: torch.Tensor,
        mask: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> torch.Tensor:
        dist = self.get_distribution(state, mask)
        if deterministic:
            return dist.mode
        return dist.sample()