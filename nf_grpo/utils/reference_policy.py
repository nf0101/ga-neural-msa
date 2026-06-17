"""
Reference policy manager for GRPO.

GRPO (Shao et al. 2024, DeepSeekMath) regularizes the trained policy
by adding a KL-divergence penalty to the loss:

    J_GRPO -= beta * D_KL(pi_theta || pi_ref)

This module provides a thin wrapper around a frozen copy of the actor
that implements:
  * a no-grad `log_prob` for an arbitrary batch of states + actions;
  * a periodic `update` that re-syncs the reference with the current
    trained policy.

Design notes
------------
* The reference is a deep copy of the actor at construction time. Its
  parameters have `requires_grad=False` and the module is kept in
  `eval()` mode permanently, so dropout / batch-norm do not perturb
  the reference distribution.
* We use `deepcopy` rather than `copy.copy` because the actor holds
  sub-modules (backbone, head, adapter) that must be independently
  copied; otherwise updates to the trained actor would also mutate
  the reference.
* `log_prob` re-enters `no_grad` explicitly, even though the parameters
  are frozen, to make autograd short-circuit cheaper and avoid building
  a graph through the reference model.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from ppo_grpo.agent.interfaces import IMSAActor


class ReferencePolicy:
    """
    Frozen snapshot of an actor, used as pi_ref in the GRPO objective.

    Typical usage:

        ref = ReferencePolicy(trained_actor)
        # ... training steps ...
        log_probs_ref = ref.log_prob(state, actions, mask=mask)
        kl_term = ... # compute Schulman's unbiased KL estimator

        # Every N steps, sync to the current trained actor:
        ref.update(trained_actor)
    """

    def __init__(self, actor: IMSAActor):
        """
        Args:
            actor: The current trained actor. A frozen deep copy is made.
        """
        self._ref_actor: IMSAActor = self._clone_frozen(actor)

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #
    def log_prob(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compute log pi_ref(actions | state) with autograd disabled.

        Args:
            state: (Batch, Rows, Len) long tensor.
            actions: (Batch, Rows, Len) long tensor with the sampled
                action for each slot.
            mask: Optional (Batch, Rows, Len) bool mask, True = valid.

        Returns:
            (Batch, Rows, Len) float tensor of log-probabilities.
        """
        with torch.no_grad():
            dist = self._ref_actor.get_distribution(state, mask=mask)
            return dist.log_prob(actions)

    def update(self, actor: IMSAActor) -> None:
        """
        Sync the reference to the current parameters of `actor`.

        This operation does NOT replace the reference object; it copies
        the state_dict in place so that existing references to this
        object (held by trainers, etc.) remain valid.
        """
        with torch.no_grad():
            self._ref_actor.load_state_dict(actor.state_dict())
            self._ref_actor.eval()

    # ------------------------------------------------------------------ #
    # Inspection helpers                                                  #
    # ------------------------------------------------------------------ #
    @property
    def ref_actor(self) -> IMSAActor:
        """Expose the underlying frozen module (read-only use expected)."""
        return self._ref_actor

    def to(self, device: str | torch.device) -> "ReferencePolicy":
        """Move the reference policy to a specific device."""
        self._ref_actor.to(device)
        return self

    # ------------------------------------------------------------------ #
    # Internal                                                            #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clone_frozen(actor: IMSAActor) -> IMSAActor:
        """Deep-copy the actor, freeze parameters, set eval mode."""
        clone = copy.deepcopy(actor)
        for p in clone.parameters():
            p.requires_grad = False
        clone.eval()
        return clone