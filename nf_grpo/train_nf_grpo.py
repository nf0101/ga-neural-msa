"""
Training entry-point for the nf_grpo pipeline.

This script mirrors the structure of `ppo_grpo/train.py` (the one your
colleague wrote) but assembles our own components:

    MSATransformerBackbone + CategoricalGapAdapter
    -> CategoricalMSA_Actor
    -> GRPO_Agent
    -> GRPOTrainerCanonical
    -> VectorizedEnvironment

Logging to TensorBoard is optional via `--no-tensorboard`. Checkpointing
supports full state restoration via `--resume <path>`.

Usage examples
--------------

Full production run, logging to TB, checkpoints every 10 epochs:

    python -m nf_grpo.train_nf_grpo

Quick sanity check (5 epochs, console only, small batches):

    python -m nf_grpo.train_nf_grpo \\
        --no-tensorboard --max-epoch 5 --batch-size 8

Resume from a previous checkpoint:

    python -m nf_grpo.train_nf_grpo \\
        --resume ./weights/checkpoint_ep50_NF_GRPO.pt
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import config as project_config  # the project's config.py at root

from ppo_grpo.data.integer import IntegerStatePreprocessor

from nf_grpo.utils.environment import NFGRPOEnvironment

from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.trainer.grpo_canonical import GRPOConfig, GRPOTrainerCanonical
from nf_grpo.utils.checkpointing import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from nf_grpo.utils.diagnostics import DiagnosticDumper, build_decoder


# ===================================================================== #
# Logging                                                               #
# ===================================================================== #
def setup_logger(level: int = logging.INFO) -> logging.Logger:
    """Console logger with timestamp; compatible with the colleague's style."""
    logger = logging.getLogger("nf_grpo.train")
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        fmt="[%(asctime)s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    ))
    logger.addHandler(handler)
    return logger


# ===================================================================== #
# CLI                                                                   #
# ===================================================================== #
def parse_args() -> argparse.Namespace:
    """Command-line flags. Defaults mirror the colleague's train.py."""
    p = argparse.ArgumentParser(
        description="Train nf_grpo agent on MSA sub-boards via GRPO."
    )

    # Data.
    p.add_argument(
        "--dataset-path", type=str, default=None,
        help="Path to the HDF5 dataset. "
             "Defaults to <FASTA_FILES_PATH>/orthodb_v12/hdf5_3x30.h5."
    )
    p.add_argument("--batch-size", type=int,
                   default=getattr(project_config, "BATCH_SIZE", 64))
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader workers. Keep 0 for HDF5 safety.")
    p.add_argument("--all-gap-penalty", type=float, default=None,
                   help="Penalità per colonna tutta-gap. None = gap_open_penalty.")
    # Training schedule.
    p.add_argument("--max-epoch", type=int,
                   default=getattr(project_config, "MAX_EPOCH", 100))
    p.add_argument("--save-freq", type=int,
                   default=getattr(project_config, "SAVE_FREQ", 10))
    p.add_argument("--lr", type=float,
                   default=getattr(project_config, "LR", 1e-4))
    p.add_argument("--diversity-bonus-coef", type=float, default=0.5,
                   help="Reward bonus = coef * std(actions) per rollout. "
                        "Penalizes uniform-output policies. 0 = off.")
    p.add_argument("--gap-curriculum", action="store_true",
                   help="Enable MAX_GAPS curriculum: 2->3->5 over training.")
    # GRPO hyperparameters.
    p.add_argument("--group-size", type=int,
                   default=getattr(project_config, "GRPO_GROUP_SIZE", 8))
    p.add_argument("--grpo-epochs", type=int, default=4)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--kl-coef", type=float, default=0.01)
    # argparse
    p.add_argument("--entropy-coef", type=float, default=0.05)
    p.add_argument("--entropy-coef-end", type=float, default=0.005,
                   help="Entropy coef at the last epoch. Linear decay.")
    p.add_argument("--ref-update-freq", type=int, default=500)

    # Backbone hyperparameters.
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)

    # Logging & checkpointing.
    p.add_argument("--no-tensorboard", action="store_true",
                   help="Disable TensorBoard logging (console only).")
    p.add_argument("--tensorboard-dir", type=str,
                   default=getattr(project_config, "TENSORBOARD_PATH",
                                   "./runs/nf_grpo"))
    p.add_argument("--checkpoint-dir", type=str,
                   default=os.path.join(
                       getattr(project_config, "MODEL_WEIGHTS_PATH", "./weights"),
                       "nf_grpo"
                   ))
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a checkpoint to resume from.")

    # Diagnostics.
    p.add_argument("--diagnostic-freq", type=int, default=5,
                   help="Dump alignments every N epochs. 0 disables.")
    p.add_argument("--diagnostic-samples", type=int, default=8,
                   help="Number of sub-boards in the fixed diagnostic batch.")

    # Device.
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")

    return p.parse_args()


# ===================================================================== #
# Dataset loading                                                       #
# ===================================================================== #
def build_dataloader(
    args: argparse.Namespace, logger: logging.Logger
) -> DataLoader:
    """Load the project's MSADataset (falls back to an error with hint)."""
    dataset_path = args.dataset_path or os.path.join(
        getattr(project_config, "FASTA_FILES_PATH", "./datasets/fasta_files"),
        "orthodb_v12/hdf5_3x30.h5",
    )
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found at: {dataset_path}\n"
            f"Hint: pass --dataset-path, or ensure the HDF5 file is built "
            f"under FASTA_FILES_PATH in config.py."
        )

    # The project expects a `dataset_module.MSADataset`; import lazily so
    # the script still imports cleanly in environments without it.
    try:
        from dataset_module import MSADataset
    except ImportError as e:
        raise ImportError(
            "`dataset_module.MSADataset` is not importable. This script "
            "reuses your colleague's dataset module; make sure it is on "
            "PYTHONPATH."
        ) from e

    dataset = MSADataset(dataset_path)
    logger.info(f"Dataset loaded: {len(dataset)} alignment blocks "
                f"from {dataset_path}.")

    def identity_collate(batch):
        """Leave batch as a Python list; preprocessor handles padding."""
        return batch

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=identity_collate,
    )


# ===================================================================== #
# Optional TensorBoard                                                  #
# ===================================================================== #
class _NullWriter:
    """No-op stand-in for SummaryWriter when TB is disabled."""
    def add_scalar(self, *a, **kw): pass
    def add_text(self, *a, **kw): pass
    def add_histogram(self, *a, **kw): pass
    def flush(self): pass
    def close(self): pass


def build_writer(args: argparse.Namespace, logger: logging.Logger):
    if args.no_tensorboard:
        logger.info("TensorBoard logging disabled (--no-tensorboard).")
        return _NullWriter()
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        logger.warning(
            "torch.utils.tensorboard not available; falling back to console."
        )
        return _NullWriter()
    logger.info(f"TensorBoard log dir: {args.tensorboard_dir}")
    return SummaryWriter(log_dir=args.tensorboard_dir)


# ===================================================================== #
# Main                                                                  #
# ===================================================================== #
def main():
    args = parse_args()
    logger = setup_logger()

    logger.info(f"Device: {args.device}")
    logger.info(f"Batch size: {args.batch_size}, group size: {args.group_size}")

    # Build the dataloader (fails early with a clear message).
    loader = build_dataloader(args, logger)

    # Preprocessor: sanitize=True is critical for the env's scatter logic.
    preprocessor = IntegerStatePreprocessor(project_config, device=args.device)

    # Build the agent (backbone + actor + adapter + optimizer).
    logger.info("Building nf_grpo agent...")
    agent = build_grpo_agent(
        project_config,
        device=args.device,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        lr=args.lr,
    )
    total_params = sum(p.numel() for p in agent.actor.parameters())
    logger.info(f"Actor parameters: {total_params:,}")
    agent.actor.eval()
    # Build the vectorized environment (reward computation on GPU).
    # We use our own env instead of the sibling-package VectorizedEnvironment,
    # because the original scoring silently ignores all-gap columns, which
    # makes the policy collapse on degenerate constant actions. See the
    # docstring of `nf_grpo.utils.scoring` for details.
    env = NFGRPOEnvironment(project_config, device=args.device,
                            all_gap_column_penalty=args.all_gap_penalty)

    # Build the trainer.
    grpo_config = GRPOConfig(
        group_size=args.group_size,
        grpo_epochs=args.grpo_epochs,
        clip_eps=args.clip_eps,
        kl_coef=args.kl_coef,
        entropy_coef=args.entropy_coef,
        ref_update_freq=args.ref_update_freq,
    )
    logger.info(f"GRPO config: {asdict(grpo_config)}")
    base_reward_fn = env.evaluate_batch
    DIVERSITY_BONUS_COEF = float(getattr(args, "diversity_bonus_coef", 0.5))

    # Mutable holder for curriculum state, updated each epoch.
    curriculum_state = {"max_gap_allowed": 5}

    def reward_fn_with_diversity(state, actions):
        rewards, extras = base_reward_fn(state, actions)

        # Curriculum: penalize actions above current max_gap_allowed.
        cur_max = curriculum_state["max_gap_allowed"]
        if cur_max < 5:
            over_limit = (actions > cur_max).float()  # (B*G, R, L)
            penalty_per_rollout = over_limit.sum(dim=(1, 2))  # (B*G,)
            rewards = rewards - 10.0 * penalty_per_rollout
            extras["curriculum_violations"] = float(
                penalty_per_rollout.mean().item()
            )

        if DIVERSITY_BONUS_COEF > 0.0:
            actions_flat = actions.reshape(actions.shape[0], -1).float()
            diversity = actions_flat.std(dim=1)
            rewards = rewards + DIVERSITY_BONUS_COEF * diversity
            extras["diversity_mean"] = float(diversity.mean().item())

        extras["max_gap_allowed"] = float(cur_max)
        return rewards, extras

    trainer = GRPOTrainerCanonical(
        agent, reward_fn_with_diversity,
        config=grpo_config, device=args.device,
    )

    # ------------------------------------------------------------------ #
    # Resume logic                                                        #
    # ------------------------------------------------------------------ #
    start_epoch = 0
    global_step = 0
    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"Resume file not found: {args.resume}")
        logger.info(f"Resuming from checkpoint: {args.resume}")
        meta = load_training_checkpoint(
            args.resume,
            agent=agent,
            ref_policy=trainer.ref_policy,
            grpo_config=grpo_config,
            map_location=args.device,
        )
        start_epoch = meta["epoch"]
        global_step = meta["step_count"]
        trainer._step_count = global_step
        logger.info(f"Resumed at epoch {start_epoch}, step {global_step}.")

    writer = build_writer(args, logger)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Diagnostic dumper (optional)                                        #
    # ------------------------------------------------------------------ #
    dumper = None
    if args.diagnostic_freq > 0:
        # Build a fixed batch by pulling the first N items from the
        # dataset via a tiny DataLoader with shuffle=False. This way
        # every diagnostic dump operates on the SAME sub-boards, so you
        # can visually track how the policy aligns them over epochs.
        from torch.utils.data import DataLoader as _DL
        diag_loader = _DL(
            loader.dataset, batch_size=args.diagnostic_samples,
            shuffle=False, num_workers=0,
            collate_fn=loader.collate_fn,
        )
        try:
            fixed_batch = next(iter(diag_loader))
        except StopIteration:
            logger.warning("Dataset is empty; disabling diagnostics.")
            fixed_batch = None

        if fixed_batch is not None:
            dumper = DiagnosticDumper(
                agent=agent,
                env=env,
                preprocessor=preprocessor,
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
                f"{args.diagnostic_samples} samples -> "
                f"{Path(args.checkpoint_dir) / 'diagnostics'}"
            )

    # ------------------------------------------------------------------ #
    # Training loop                                                       #
    # ------------------------------------------------------------------ #
    logger.info(f"Starting training from epoch {start_epoch} to "
                f"{args.max_epoch}...")

    try:
        for epoch in range(start_epoch, args.max_epoch):
            progress = epoch / max(1, args.max_epoch - 1)
            current_ent = args.entropy_coef + progress * (
                    args.entropy_coef_end - args.entropy_coef
            )
            trainer.config.entropy_coef = current_ent

            # Gap curriculum: 2 -> 3 -> 5
            if args.gap_curriculum:
                if progress < 0.33:
                    curriculum_state["max_gap_allowed"] = 2
                elif progress < 0.66:
                    curriculum_state["max_gap_allowed"] = 3
                else:
                    curriculum_state["max_gap_allowed"] = 5
            else:
                curriculum_state["max_gap_allowed"] = 5

            trainer.config.entropy_coef = current_ent
            epoch_start = time.time()
            n_batches = 0
            running = {
                "loss": 0.0, "policy_loss": 0.0, "kl_loss": 0.0,
                "avg_reward": 0.0, "clip_fraction": 0.0, "approx_kl": 0.0,
            }

            t_dataload = 0.0
            t_preproc = 0.0
            t_train = 0.0

            prev_t = time.perf_counter()
            for batch in loader:
                t_dataload += time.perf_counter() - prev_t

                t0 = time.perf_counter()
                state = preprocessor(batch, sanitize=True)
                t_preproc += time.perf_counter() - t0

                t0 = time.perf_counter()
                metrics = trainer.train_step(state)
                #if args.device == "cuda":
                    #torch.cuda.synchronize()  # wait for GPU ops
                t_train += time.perf_counter() - t0

                global_step += 1
                n_batches += 1

                # Accumulate per-epoch running averages.
                for k in running:
                    running[k] += getattr(metrics, k)

                # Per-step TensorBoard scalars.
                for k, v in metrics.as_dict().items():
                    writer.add_scalar(f"train/{k}", v, global_step=global_step)
                prev_t = time.perf_counter()

            # End of epoch: console summary.
            if n_batches > 0:
                avgs = {k: v / n_batches for k, v in running.items()}
                dt = time.time() - epoch_start
                logger.info(
                    f"Epoch {epoch + 1:>3d}/{args.max_epoch}  "
                    f"[{dt:5.1f}s | {n_batches} batches]  "
                    f"  [timing] dataload={t_dataload:.1f}s  "
                    f"preproc={t_preproc:.1f}s  train={t_train:.1f}s "
                    f"loss={avgs['loss']:+.4f}  "
                    f"policy={avgs['policy_loss']:+.4f}  "
                    f"kl={avgs['kl_loss']:+.4f}  "
                    f"reward={avgs['avg_reward']:+.2f}  "
                    f"clip_frac={avgs['clip_fraction']:.3f}  "
                    f"approx_kl={avgs['approx_kl']:.4f}"
                )
                for k, v in avgs.items():
                    writer.add_scalar(
                        f"epoch/{k}", v, global_step=epoch + 1
                    )

            # Diagnostic alignment dump (periodic).
            if (
                dumper is not None
                and args.diagnostic_freq > 0
                and (epoch + 1) % args.diagnostic_freq == 0
            ):
                try:
                    dumper.dump(epoch=epoch + 1)
                except Exception as e:
                    logger.warning(
                        f"Diagnostic dump failed at epoch {epoch + 1}: {e}"
                    )

            # Periodic checkpoint.
            if (epoch + 1) % args.save_freq == 0:
                ckpt_path = Path(args.checkpoint_dir) / (
                    f"checkpoint_ep{epoch + 1}_NF_GRPO.pt"
                )
                save_training_checkpoint(
                    ckpt_path,
                    agent=agent,
                    ref_policy=trainer.ref_policy,
                    step_count=global_step,
                    epoch=epoch + 1,
                    grpo_config=grpo_config,
                    extra={"wall_clock_s": time.time() - epoch_start},
                )
                logger.info(f"Saved checkpoint: {ckpt_path}")

    except KeyboardInterrupt:
        logger.warning("Training interrupted (Ctrl+C). Saving emergency "
                       "checkpoint...")
        emergency = Path(args.checkpoint_dir) / "interrupted_NF_GRPO.pt"
        save_training_checkpoint(
            emergency,
            agent=agent,
            ref_policy=trainer.ref_policy,
            step_count=global_step,
            epoch=epoch + 1 if "epoch" in dir() else start_epoch,
            grpo_config=grpo_config,
            extra={"reason": "KeyboardInterrupt"},
        )
        logger.info(f"Emergency checkpoint saved: {emergency}")
        writer.close()
        return

    # Final checkpoint.
    final = Path(args.checkpoint_dir) / "final_NF_GRPO.pt"
    save_training_checkpoint(
        final,
        agent=agent,
        ref_policy=trainer.ref_policy,
        step_count=global_step,
        epoch=args.max_epoch,
        grpo_config=grpo_config,
        extra={"status": "completed"},
    )
    logger.info(f"Training complete. Final checkpoint: {final}")
    writer.close()


if __name__ == "__main__":
    main()