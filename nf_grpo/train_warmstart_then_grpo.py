"""
Two-phase training entry point: supervised warm-start, then GRPO.

Phase 1: Supervised warm-start
    Loads the warm-start HDF5 (built by build_warmstart_dataset.py),
    trains the policy to mimic MUSCLE alignments via cross-entropy with
    label smoothing. This gives the policy a non-degenerate starting
    point, avoiding the "always zero" or "always max" attractors we've
    seen with from-scratch GRPO.

Phase 2: GRPO fine-tuning
    Loads the original (unfiltered) dataset and runs canonical GRPO
    from the warm-started actor. A fresh optimizer is built so that
    AdamW momentum from the CE phase does not contaminate the policy-
    gradient updates.

Usage
-----

    python -m nf_grpo.train_warmstart_then_grpo \\
        --dataset-path datasets/fasta_files/orthodb_v12/hdf5_3x30_metazoa.h5 \\
        --warmstart-dataset datasets/fasta_files/orthodb_v12/hdf5_3x30_metazoa_warmstart.h5 \\
        --supervised-epochs 10 \\
        --grpo-max-epoch 20 \\
        --batch-size 16 --group-size 16 \\
        --checkpoint-dir weights/nf_grpo_warmstart
"""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

import config as project_config

from ppo_grpo.data.integer import IntegerStatePreprocessor

from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.data.warmstart_dataset import WarmStartDataset
from nf_grpo.trainer.grpo_canonical import GRPOConfig, GRPOTrainerCanonical
from nf_grpo.trainer.supervised_warmstart import (
    SupervisedConfig,
    SupervisedWarmStartTrainer,
)
from nf_grpo.utils.checkpointing import save_training_checkpoint
from nf_grpo.utils.diagnostics import DiagnosticDumper, build_decoder
from nf_grpo.utils.environment import NFGRPOEnvironment


# --------------------------------------------------------------------- #
# Logging helpers                                                       #
# --------------------------------------------------------------------- #
def build_logger() -> logging.Logger:
    logger = logging.getLogger("nf_grpo.warmstart_then_grpo")
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s",
                                         datefmt="%H:%M:%S"))
        logger.addHandler(h)
    logger.setLevel(logging.INFO)
    return logger


class _NullWriter:
    """No-op SummaryWriter stub."""
    def add_scalar(self, *a, **kw): pass
    def add_text(self, *a, **kw): pass
    def add_histogram(self, *a, **kw): pass
    def flush(self): pass
    def close(self): pass


def _metrics_to_dict(metrics) -> dict:
    """Uniform dict view for metrics that may be a dataclass or a dict."""
    if isinstance(metrics, dict):
        return metrics
    from dataclasses import asdict, is_dataclass
    if is_dataclass(metrics):
        return asdict(metrics)
    # Object with public attributes (best effort).
    return {k: getattr(metrics, k) for k in dir(metrics)
            if not k.startswith("_") and not callable(getattr(metrics, k))}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _NontrivialWarmStartBoards(Dataset):
    def __init__(self, warmstart_h5_path: str):
        with h5py.File(warmstart_h5_path, "r") as hf:
            targets = hf["targets"][...]
            has_gap = (targets > 0).any(axis=(1, 2))
            self._states = hf["states"][has_gap]

    def __len__(self) -> int:
        return int(self._states.shape[0])

    def __getitem__(self, idx: int):
        return [row.tolist() for row in self._states[idx]]


# --------------------------------------------------------------------- #
# CLI                                                                   #
# --------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Supervised warm-start then GRPO training.",
    )

    # Datasets.
    p.add_argument("--dataset-path", type=str, required=True,
                   help="Full HDF5 dataset for GRPO phase.")
    p.add_argument("--warmstart-dataset", type=str, required=True,
                   help="Warm-start HDF5 built by build_warmstart_dataset.py.")

    # Phase 1 (supervised) hyperparameters.
    p.add_argument("--supervised-epochs", type=int, default=5,
                   help="Number of epochs for the supervised warm-start phase.")
    p.add_argument("--supervised-lr", type=float, default=1e-4,
                   help="Learning rate for the supervised phase.")
    p.add_argument("--supervised-batch-size", type=int, default=64,
                   help="Batch size for the supervised phase.")
    p.add_argument("--label-smoothing", type=float, default=0.0,
                   help="Cross-entropy label smoothing.")

    # Phase 2 (GRPO) hyperparameters.
    p.add_argument("--grpo-max-epoch", type=int, default=20,
                   help="Number of epochs for the GRPO phase.")
    p.add_argument("--batch-size", type=int, default=16,
                   help="Batch size for GRPO.")
    p.add_argument("--group-size", type=int, default=64,
                   help="Group size (rollouts per prompt) for GRPO.")
    p.add_argument("--grpo-epochs", type=int, default=2,
                   help="PPO-style inner epochs per GRPO train_step.")
    p.add_argument("--lr", type=float, default=3e-4,
                   help="Learning rate for GRPO phase.")
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--kl-coef", type=float, default=0.1)
    p.add_argument("--kl-coef-warmstart", type=float, default=0.1,
                   help="KL penalty against the frozen warm-start teacher. "
                        "Set to 0 to disable the anchor. Recommended: 0.1.")
    p.add_argument("--entropy-coef", type=float, default=0.005)
    p.add_argument("--ref-update-freq", type=int, default=1000)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)

    p.add_argument("--sp-mode", type=str, default="env", choices=("env", "official"))
    p.add_argument("--sp-coef", type=float, default=1.0)
    p.add_argument("--em-coef", type=float, default=0.0)
    p.add_argument("--soft-em-coef", type=float, default=0.0)
    p.add_argument("--cs-coef", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--save-freq", type=int, default=10)
    p.add_argument("--train-subset", type=str, default="all", choices=("all", "nontrivial"))

    # General.
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint-dir", type=str,
                   default="weights/nf_grpo_warmstart")
    p.add_argument("--diagnostic-freq", type=int, default=5)
    p.add_argument("--diagnostic-samples", type=int, default=8)
    p.add_argument("--skip-supervised", action="store_true",
                   help="Skip phase 1 and go straight to GRPO "
                        "(for debugging or if a warmstart ckpt exists).")
    p.add_argument("--resume-warmstart", type=str, default=None,
                   help="Path to a warmstart checkpoint; skip phase 1.")
    p.add_argument("--gap-class-weight", type=float, default=1.0)
    return p.parse_args()


# --------------------------------------------------------------------- #
# Phase 1: Supervised warm-start                                        #
# --------------------------------------------------------------------- #
def run_supervised_phase(
    agent,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> str:
    """
    Run the supervised warm-start phase on the filtered warmstart HDF5.

    Returns:
        Path to the saved warmstart checkpoint.
    """
    logger.info("=" * 60)
    logger.info("PHASE 1: Supervised warm-start via cross-entropy")
    logger.info("=" * 60)

    dataset = WarmStartDataset(args.warmstart_dataset)
    logger.info(
        f"Warm-start dataset: {len(dataset)} boards "
        f"(shape {dataset.board_shape})"
    )
    loader_generator = None
    if args.seed is not None:
        loader_generator = torch.Generator()
        loader_generator.manual_seed(args.seed)

    loader = DataLoader(
        dataset,
        batch_size=args.supervised_batch_size,
        shuffle=True,
        num_workers=0,
        generator=loader_generator,
    )

    trainer = SupervisedWarmStartTrainer(
        agent,
        config=SupervisedConfig(
            lr=args.supervised_lr,
            label_smoothing=args.label_smoothing,
            gap_class_weight=args.gap_class_weight
        ),
        device=args.device,
    )

    ckpt_dir = Path(args.checkpoint_dir) / "warmstart"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "warmstart_final.pt"

    for epoch in range(args.supervised_epochs):
        epoch_start = time.time()
        running = {"loss": 0.0, "accuracy": 0.0, "perplexity": 0.0, "nz_recall": 0.0, "fp_rate": 0.0}
        n_batches = 0

        for state, target in loader:
            metrics = trainer.train_step(state, target)
            for k, v in metrics.items():
                running[k] += v
            n_batches += 1

        dt = time.time() - epoch_start
        avg = {k: v / max(1, n_batches) for k, v in running.items()}
        logger.info(
            f"[SUP ep{epoch + 1:>2d}/{args.supervised_epochs}]  "
            f"[{dt:5.1f}s | {n_batches} batches]  "
            f"loss={avg['loss']:.4f}  "
            f"acc={avg['accuracy']:.3f}  "
            f"ppx={avg['perplexity']:.2f} "
            f"nz_rec={avg['nz_recall']:.3f}  fp={avg['fp_rate']:.4f}"
        )

    # Save the actor state_dict (no optimizer — GRPO builds its own).
    torch.save(
        {"actor_state_dict": agent.actor.state_dict()},
        ckpt_path,
    )
    logger.info(f"Saved warmstart checkpoint: {ckpt_path}")

    # Release the HDF5 handle so the file is closeable on Windows.
    dataset.close()
    return str(ckpt_path)


# --------------------------------------------------------------------- #
# Phase 2: GRPO                                                         #
# --------------------------------------------------------------------- #
def run_grpo_phase(
    agent,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> None:
    """Run the GRPO training phase using the pre-warmstarted actor."""
    logger.info("=" * 60)
    logger.info("PHASE 2: GRPO fine-tuning")
    logger.info("=" * 60)

    if args.seed is not None:
        set_seed(args.seed)

    # Dataset + loader
    try:
        from dataset_module import MSADataset
    except ImportError:
        logger.error("Cannot import dataset_module.MSADataset.")
        sys.exit(1)

    full_dataset = MSADataset(args.dataset_path)
    if args.train_subset == "nontrivial":
        with h5py.File(args.warmstart_dataset, "r") as hf:
            has_gap = (hf["targets"][...] > 0).any(axis=(1, 2))
        if len(has_gap) == len(full_dataset):
            indices = [int(i) for i in np.flatnonzero(has_gap)]
            dataset = Subset(full_dataset, indices)
        else:
            logger.warning(
                f"Warm-start ({len(has_gap)} board) e dataset "
                f"({len(full_dataset)} board) hanno lunghezze diverse: "
                f"uso gli stati del file di warm-start."
            )
            dataset = _NontrivialWarmStartBoards(args.warmstart_dataset)
    else:
        dataset = full_dataset
        logger.info(f"Full dataset: {len(dataset)} boards from {args.dataset_path}")

    def identity_collate(batch):
        return batch

    loader_generator = None
    if args.seed is not None:
        loader_generator = torch.Generator()
        loader_generator.manual_seed(args.seed)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=identity_collate,
        generator=loader_generator,
    )

    # Env + preprocessor (use our fixed scoring env).
    env = NFGRPOEnvironment(
        project_config,
        device=args.device,
        sp_mode=args.sp_mode,
        sp_coef=args.sp_coef,
        em_coef=args.em_coef,
        soft_em_coef=args.soft_em_coef,
        cs_coef=args.cs_coef,
        group_size=args.group_size,
    )
    logger.info(
        f"Reward config: sp_mode={args.sp_mode}  sp_coef={args.sp_coef}  "
        f"em_coef={args.em_coef}  soft_em_coef={args.soft_em_coef}  cs_coef={args.cs_coef}"
    )
    preprocessor = IntegerStatePreprocessor(project_config, device=args.device)

    # Fresh GRPO trainer (fresh AdamW momentum).
    # Reset agent.optimizer here so that (a) the learning rate is the
    # GRPO one, and (b) any momentum accumulated during the supervised
    # phase is wiped out — policy-gradient updates have a different
    # statistics profile than cross-entropy updates.
    agent.optimizer = torch.optim.Adam(
        agent.actor.parameters(), lr=args.lr,
    )
    agent.actor.eval()
    # Snapshot the warm-started actor as a FROZEN teacher. This is
    # passed to the GRPO trainer as an anchor against catastrophic
    # forgetting: the policy will be penalized for drifting too far
    # from the MUSCLE-trained distribution.
    #
    # Only build the anchor if the coef is > 0 (saves a deep-copy and
    # one no-grad forward per step otherwise).
    warmstart_ref = None
    if args.kl_coef_warmstart > 0.0:
        from nf_grpo.utils.reference_policy import ReferencePolicy
        warmstart_ref = ReferencePolicy(agent.actor).to(args.device)
        logger.info(
            f"Warm-start anchor ENABLED (kl_coef_warmstart="
            f"{args.kl_coef_warmstart}). Policy will be KL-constrained "
            f"against the supervised teacher."
        )
    else:
        logger.info("Warm-start anchor DISABLED (kl_coef_warmstart=0).")

    grpo_cfg = GRPOConfig(
        group_size=args.group_size,
        grpo_epochs=args.grpo_epochs,
        clip_eps=args.clip_eps,
        kl_coef=args.kl_coef,
        kl_coef_warmstart=args.kl_coef_warmstart,
        entropy_coef=args.entropy_coef,
        ref_update_freq=args.ref_update_freq,
        grad_clip_norm=args.grad_clip_norm,
    )
    logger.info(f"GRPO config: {vars(grpo_cfg)}")

    trainer = GRPOTrainerCanonical(
        agent=agent,
        reward_fn=env.evaluate_batch,
        config=grpo_cfg,
        device=args.device,
        warmstart_ref=warmstart_ref,
    )

    # Diagnostic dumper.
    writer = _NullWriter()
    dumper = None
    if args.diagnostic_freq > 0:
        from torch.utils.data import DataLoader as _DL
        diag_loader = _DL(
            loader.dataset,
            batch_size=args.diagnostic_samples,
            shuffle=False, num_workers=0,
            collate_fn=identity_collate,
        )
        try:
            fixed_batch = next(iter(diag_loader))
        except StopIteration:
            fixed_batch = None
        if fixed_batch is not None:
            dumper = DiagnosticDumper(
                agent=agent, env=env, preprocessor=preprocessor,
                fixed_batch=fixed_batch,
                decoder=build_decoder(project_config),
                output_dir=Path(args.checkpoint_dir) / "diagnostics",
                writer=writer,
                max_gaps=getattr(project_config, "MAX_GAPS_PER_POS", 5),
                padding_idx=getattr(project_config, "PADDING_TOKEN", 0),
                logger=logger,
            )
            logger.info(
                f"Diagnostics enabled: every {args.diagnostic_freq} epochs, "
                f"{args.diagnostic_samples} samples"
            )

    # Training loop.
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    extra_meta = {
        "phase": "grpo",
        "seed": args.seed,
        "sp_mode": args.sp_mode,
        "sp_coef": args.sp_coef,
        "em_coef": args.em_coef,
        "soft_em_coef": args.soft_em_coef,
        "cs_coef": args.cs_coef,
        "train_subset": args.train_subset,
    }

    for epoch in range(args.grpo_max_epoch):
        epoch_start = time.time()
        running = {
            "loss": 0.0, "policy_loss": 0.0, "kl_loss": 0.0,
            "kl_loss_warmstart": 0.0,
            "avg_reward": 0.0, "clip_fraction": 0.0, "approx_kl": 0.0,
        }
        env_running: dict[str, float] = {}
        n_batches = 0

        for batch in loader:
            state = preprocessor(batch, sanitize=True)
            metrics = trainer.train_step(state)
            metrics_dict = _metrics_to_dict(metrics)
            for k in list(running.keys()):
                if k in metrics_dict:
                    running[k] += float(metrics_dict[k])
            last_env_metrics = getattr(env, "last_metrics", None)
            if last_env_metrics:
                for k, v in last_env_metrics.items():
                    env_running[k] = env_running.get(k, 0.0) + float(v)
            n_batches += 1

        if n_batches > 0:
            avgs = {k: v / n_batches for k, v in running.items()}
            dt = time.time() - epoch_start
            logger.info(
                f"[GRPO ep{epoch + 1:>2d}/{args.grpo_max_epoch}]  "
                f"[{dt:5.1f}s | {n_batches} batches]  "
                f"loss={avgs['loss']:+.4f}  "
                f"policy={avgs['policy_loss']:+.4f}  "
                f"kl={avgs['kl_loss']:+.4f}  "
                f"kl_ws={avgs['kl_loss_warmstart']:+.4f}  "
                f"reward={avgs['avg_reward']:+.2f}  "
                f"clip_frac={avgs['clip_fraction']:.3f}  "
                f"approx_kl={avgs['approx_kl']:.4f}"
            )
            if env_running:
                env_avgs = {k: v / n_batches for k, v in env_running.items()}
                logger.info(
                    f"[ENV  ep{epoch + 1:>2d}/{args.grpo_max_epoch}]  "
                    f"SP={env_avgs.get('SP', 0.0):+.2f} (std={env_avgs.get('SP_std', 0.0):.2f})  "
                    f"EM={env_avgs.get('EM', 0.0):.2f} (std={env_avgs.get('EM_std', 0.0):.2f})  "
                    f"softEM={env_avgs.get('softEM', 0.0):.2f} (std={env_avgs.get('softEM_std', 0.0):.2f})  "
                    f"CS={env_avgs.get('CS', 0.0):.3f} (std={env_avgs.get('CS_std', 0.0):.3f})  "
                    f"AL={env_avgs.get('AL', 0.0):.2f}"
                )

        # Diagnostic dump.
        if (
            dumper is not None
            and args.diagnostic_freq > 0
            and (epoch + 1) % args.diagnostic_freq == 0
        ):
            try:
                dumper.dump(epoch=epoch + 1)
            except Exception as e:
                logger.warning(f"Diagnostic dump failed: {e}")

        # Periodic checkpoint every --save-freq epochs.
        if args.save_freq > 0 and (epoch + 1) % args.save_freq == 0:
            ckpt = ckpt_dir / f"grpo_ep{epoch + 1}.pt"
            save_training_checkpoint(
                path=str(ckpt),
                agent=agent,
                ref_policy=trainer.ref_policy,
                step_count=trainer._step_count,
                epoch=epoch + 1,
                grpo_config=grpo_cfg,
                extra=extra_meta,
            )
            logger.info(f"Saved GRPO checkpoint: {ckpt}")

    # Final checkpoint.
    final = ckpt_dir / "grpo_final.pt"
    save_training_checkpoint(
        path=str(final),
        agent=agent,
        ref_policy=trainer.ref_policy,
        step_count=trainer._step_count,
        epoch=args.grpo_max_epoch,
        grpo_config=grpo_cfg,
        extra=extra_meta,
    )
    logger.info(f"Training complete. Final checkpoint: {final}")


# --------------------------------------------------------------------- #
# Main                                                                  #
# --------------------------------------------------------------------- #
def main():
    args = parse_args()
    logger = build_logger()

    if args.seed is not None:
        set_seed(args.seed)
        logger.info(f"Random seed fixed to: {args.seed}")

    logger.info(f"Device: {args.device}")
    logger.info(f"Checkpoint dir: {args.checkpoint_dir}")

    # Build agent once. It will be mutated in place by both trainers.
    agent = build_grpo_agent(project_config, device=args.device)
    n_params = sum(p.numel() for p in agent.actor.parameters())
    logger.info(f"Actor parameters: {n_params:,}")

    # Phase 1: Supervised warm-start (unless skipped).
    if args.resume_warmstart:
        ckpt = torch.load(args.resume_warmstart, map_location=args.device, weights_only=True)
        agent.actor.load_state_dict(ckpt["actor_state_dict"])
        logger.info(f"Resumed warmstart from: {args.resume_warmstart}")
    elif args.skip_supervised:
        logger.info("Skipping supervised phase (--skip-supervised).")
    else:
        run_supervised_phase(agent, args, logger)

    # Phase 2: GRPO.
    run_grpo_phase(agent, args, logger)


if __name__ == "__main__":
    main()
