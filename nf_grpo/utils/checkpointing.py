"""
Checkpoint utilities for nf_grpo training.

The GRPO_Agent.save/load from the `ppo_grpo` package only persists the
actor's state_dict. For a training run that can be resumed cleanly we
need more:

    * optimizer state (so momentum / Adam moments survive restart);
    * reference policy state (otherwise restart picks a stale pi_ref);
    * global step counter (so schedules based on step count stay aligned);
    * the hyperparameter config (so we can detect incompatible resumes).

This module provides `save_training_checkpoint` and
`load_training_checkpoint` that bundle all of the above into a single
.pt file. They are deliberately kept as free functions (not methods on
the trainer) so the trainer's public API stays minimal and these
utilities can be imported by eval scripts too.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch

from ppo_grpo.agent.grpo_agent import GRPO_Agent

from nf_grpo.trainer.grpo_canonical import GRPOConfig
from nf_grpo.utils.reference_policy import ReferencePolicy


# Current version string for the checkpoint payload format. Bump this
# whenever the dict keys change in an incompatible way.
CHECKPOINT_VERSION = "1.0"


def save_training_checkpoint(
    path: str | Path,
    *,
    agent: GRPO_Agent,
    ref_policy: ReferencePolicy,
    step_count: int,
    epoch: int,
    grpo_config: GRPOConfig,
    extra: dict[str, Any] | None = None,
    save_rng_state: bool = True,
) -> None:
    """
    Persist the full training state to disk.

    Args:
        path: Destination file. Parent directory is created if missing.
        agent: The GRPO_Agent currently being trained.
        ref_policy: The frozen reference policy manager.
        step_count: Global step counter (number of train_step calls so far).
        epoch: Current epoch index (for human readability in logs).
        grpo_config: The GRPOConfig used for this run, stored as-is so
            we can verify compatibility at load time.
        extra: Optional free-form dict for run metadata (git sha, dataset
            path, wall-clock time, ...). Not required for resume.
        save_rng_state: If True (default), persist PyTorch's global RNG
            state so `load_training_checkpoint(..., restore_rng=True)`
            produces a bit-identical continuation. If False, the
            trajectory after resume will be statistically similar but
            may diverge numerically due to different sampling.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "version": CHECKPOINT_VERSION,
        "actor_state": agent.actor.state_dict(),
        "ref_actor_state": ref_policy.ref_actor.state_dict(),
        "optimizer_state": agent.optimizer.state_dict(),
        "step_count": int(step_count),
        "epoch": int(epoch),
        "grpo_config": dataclasses.asdict(grpo_config),
        "extra": extra or {},
    }
    if save_rng_state:
        payload["rng_state_cpu"] = torch.get_rng_state()
        if torch.cuda.is_available():
            payload["rng_state_cuda"] = torch.cuda.get_rng_state_all()
    torch.save(payload, path)


def load_training_checkpoint(
    path: str | Path,
    *,
    agent: GRPO_Agent,
    ref_policy: ReferencePolicy,
    grpo_config: GRPOConfig,
    strict_config: bool = True,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """
    Restore training state from disk into existing objects.

    We do NOT construct new agent/ref_policy here: the caller has
    already built them (via `build_grpo_agent` and the trainer's
    constructor), and the factory is where "how to build" lives.
    Load thus only RESTORES state into the existing objects.

    Args:
        path: Source checkpoint file.
        agent: The freshly-built GRPO_Agent (with random weights).
        ref_policy: The reference manager created by the trainer.
        grpo_config: The config we intend to use for the resumed run.
        strict_config: If True, raise if the checkpoint's GRPO config
            disagrees with the current one (except for `grad_clip_norm`
            and `entropy_coef` which are safe to tune mid-run).
        restore_rng: If True (default), also restore PyTorch's global
            RNG state, giving bit-identical continuation. Set False for
            e.g. hyperparameter sweeps where you want statistical
            continuation from the same parameters but fresh randomness.
        map_location: Passed to `torch.load`.

    Returns:
        A dict with the restored run metadata:
            {
                "step_count": int,
                "epoch": int,
                "extra": dict,
            }

    Raises:
        ValueError: If `strict_config` is True and GRPOConfig differs
            in an algorithmic field.
        RuntimeError: If the checkpoint version is unknown.
    """
    path = Path(path)
    payload = torch.load(path, map_location=map_location, weights_only=False)

    # Version check.
    version = payload.get("version")
    if version != CHECKPOINT_VERSION:
        raise RuntimeError(
            f"Checkpoint version mismatch: file has {version!r}, "
            f"code expects {CHECKPOINT_VERSION!r}. Manual migration needed."
        )

    # Config compatibility check.
    if strict_config:
        _assert_config_compatible(
            stored=payload["grpo_config"],
            current=dataclasses.asdict(grpo_config),
        )

    # Restore tensors.
    agent.actor.load_state_dict(payload["actor_state"])
    ref_policy.ref_actor.load_state_dict(payload["ref_actor_state"])
    agent.optimizer.load_state_dict(payload["optimizer_state"])

    # Freeze the reference again (load_state_dict preserves dtype/shape
    # but not `requires_grad`, which is a module-level attribute).
    for p in ref_policy.ref_actor.parameters():
        p.requires_grad = False
    ref_policy.ref_actor.eval()

    # Optionally restore the global RNG state for bit-identical resume.
    if restore_rng and "rng_state_cpu" in payload:
        rng_cpu = payload["rng_state_cpu"]
        if not isinstance(rng_cpu, torch.ByteTensor):
            rng_cpu = rng_cpu.to(dtype=torch.uint8).cpu()
        torch.set_rng_state(rng_cpu)
        if (
                "rng_state_cuda" in payload
                and torch.cuda.is_available()
        ):
            rng_cuda = payload["rng_state_cuda"]
            fixed = []
            for t in rng_cuda:
                if not isinstance(t, torch.ByteTensor):
                    t = t.to(dtype=torch.uint8).cpu()
                fixed.append(t)
            torch.cuda.set_rng_state_all(fixed)

    return {
        "step_count": int(payload["step_count"]),
        "epoch": int(payload["epoch"]),
        "extra": payload.get("extra", {}),
    }


# --------------------------------------------------------------------- #
# Internal helpers                                                      #
# --------------------------------------------------------------------- #
# Fields whose values may legitimately change mid-run (the restart just
# uses the new value). Everything else is considered algorithmic and
# must match for a strict resume.
_TUNABLE_FIELDS: frozenset[str] = frozenset({
    "grad_clip_norm",
    "entropy_coef",
    "ref_update_freq",   # can be tuned without invalidating training
})


def _assert_config_compatible(
    stored: dict[str, Any], current: dict[str, Any]
) -> None:
    """Compare two GRPOConfig-as-dict; raise on algorithmic mismatch."""
    algorithmic = set(stored.keys()) - _TUNABLE_FIELDS
    diffs = [
        (k, stored[k], current.get(k))
        for k in algorithmic
        if stored[k] != current.get(k)
    ]
    if diffs:
        details = "; ".join(
            f"{k}: checkpoint={s!r} vs current={c!r}"
            for k, s, c in diffs
        )
        raise ValueError(
            f"GRPOConfig mismatch on algorithmic fields: {details}. "
            f"Pass strict_config=False to override, or resume with "
            f"matching hyperparameters."
        )