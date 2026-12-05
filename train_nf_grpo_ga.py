"""
Train GRPO with GA-in-the-loop environment (Path A).

Differences from train_nf_grpo.py:
  * Uses GAEnvironment (parent population evolves via NSGA-II).
  * Reward = delta-SP on the parent board, not absolute SP on the
    sub-board.
  * No curriculum on max_gaps, no diversity bonus: the delta reward
    is naturally well-shaped (zero for "no change", positive for
    improvement, negative for degradation).
  * Each training step:
      1. ga_env.reset_state(B) -> sub-boards
      2. agent rollouts with group_size G
      3. ga_env.evaluate_batch -> rewards
      4. GRPO update on the rollouts

Usage
-----
    python -m nf_grpo.train_nf_grpo_ga \\
        --dataset-path datasets/fasta_files/mixed_3x30.h5 \\
        --max-epoch 30 --batch-size 16 --group-size 16 \\
        --population-size 32 --evolve-freq 200 \\
        --lr 1e-5 --kl-coef 0.1 --entropy-coef 0.01 \\
        --diagnostic-freq 5 --diagnostic-samples 8 \\
        --checkpoint-dir weights/grpo_ga
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

import config

from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.trainer.grpo_canonical import GRPOConfig, GRPOTrainerCanonical
from nf_grpo.utils.checkpointing import (
    save_training_checkpoint, load_training_checkpoint
)
from ga_env import _board_sp_score
from nf_grpo.utils.diagnostics import build_decoder
from ga_env import GAEnvironment


# --------------------------------------------------------------------- #
def build_logger() -> logging.Logger:
    logger = logging.getLogger("nf_grpo.train_ga")
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(h)
    logger.setLevel(logging.INFO)
    return logger


# --------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    # Data + training basics.
    p.add_argument("--dataset-path", type=str, required=True)
    p.add_argument("--max-epoch", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--grpo-epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--kl-coef", type=float, default=0.1)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--ref-update-freq", type=int, default=1000)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--sub-extraction", choices=["worst", "random"],
                   default="worst")
    p.add_argument("--warmstart-ssw", type=str, default=None,
                   help="Path to SSW checkpoint; loads only backbone weights.")
    # GA-specific.
    p.add_argument("--population-size", type=int, default=32,
                   help="Number of parent boards kept in the GA population.")
    p.add_argument("--evolve-freq", type=int, default=200,
                   help="Run NSGA-II evolution every N steps.")
    p.add_argument("--ga-mode", type=str, default="sp",
                   choices=["sp", "cs", "mo"])
    p.add_argument("--freeze-backbone", action="store_true")

    # Logging + checkpoints.
    p.add_argument("--diagnostic-freq", type=int, default=5)
    p.add_argument("--diagnostic-samples", type=int, default=8)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint-dir", type=str, default="weights/grpo_ga")
    p.add_argument("--ckpt-freq", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--no-tensorboard", action="store_true")
    p.add_argument("--stall-patience", type=int, default=20)
    return p.parse_args()


# --------------------------------------------------------------------- #
def load_seed_boards(h5_path: str, max_boards: int | None = None) -> list[list[list[int]]]:
    """Load seed boards from an HDF5 file (alignments dataset)."""
    boards = []
    with h5py.File(h5_path, "r") as f:
        arr = f["alignments"][:]                            # (N, R, L)
    if max_boards is not None:
        arr = arr[:max_boards]
    for i in range(arr.shape[0]):
        board = [arr[i, r].tolist() for r in range(arr.shape[1])]
        boards.append(board)
    return boards


# --------------------------------------------------------------------- #
def main():
    args = parse_args()
    logger = build_logger()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    logger.info(f"Device: {args.device}")
    logger.info(f"Checkpoint dir: {args.checkpoint_dir}")
    logger.info(f"Dataset: {args.dataset_path}")
    logger.info(f"GA: population={args.population_size}, "
                f"evolve_freq={args.evolve_freq}")

    # ---- Load seeds + build GA environment. ----
    seed_boards = load_seed_boards(args.dataset_path, max_boards=20000)
    logger.info(f"Loaded {len(seed_boards)} seed boards.")

    ga_env = GAEnvironment(
        seed_boards=seed_boards,
        population_size=args.population_size,
        device=args.device,
        evolve_freq=args.evolve_freq,
        mode=args.ga_mode,
        rng_seed=args.seed,
        sub_extraction=args.sub_extraction,
    )

    # ---- Build agent. ----
    logger.info("Building GRPO agent...")
    agent = build_grpo_agent(config, device=args.device)
    n_params = sum(p.numel() for p in agent.actor.parameters())
    logger.info(f"Actor parameters: {n_params:,}")
    if args.warmstart_ssw:
        logger.info(f"Warmstart from SSW backbone: {args.warmstart_ssw}")
        ssw_ckpt = torch.load(args.warmstart_ssw, map_location=args.device,
                              weights_only=False)
        backbone_sd = ssw_ckpt["backbone_state_dict"]
        # The actor backbone is at agent.actor.backbone (verify this path).
        missing, unexpected = agent.actor.backbone.load_state_dict(
            backbone_sd, strict=False
        )
        logger.info(f"  loaded backbone. missing={len(missing)} "
                    f"unexpected={len(unexpected)}")
    agent.actor.eval()
    # ---- Build trainer. ----
    grpo_cfg = GRPOConfig(
        group_size=args.group_size,
        grpo_epochs=args.grpo_epochs,
        clip_eps=args.clip_eps,
        kl_coef=args.kl_coef,
        kl_coef_warmstart=0.0,
        entropy_coef=args.entropy_coef,
        ref_update_freq=args.ref_update_freq,
        grad_clip_norm=args.grad_clip_norm,
        min_group_std=1e-8,
    )
    logger.info(f"GRPO config: {grpo_cfg.__dict__}")

    if args.warmstart_ssw and args.freeze_backbone:
        for p in agent.actor.backbone.parameters():
            p.requires_grad = False
        n_frozen = sum(1 for p in agent.actor.backbone.parameters())
        n_train = sum(p.numel() for p in agent.actor.parameters() if p.requires_grad)
        logger.info(f"  frozen {n_frozen} backbone params, "
                    f"trainable: {n_train:,}")

    # Custom reward fn that primes the GA env each batch.
    def reward_fn_ga(state, actions):
        rewards, metrics = ga_env.evaluate_batch(state, actions)
        # Anti-collapse: penalizza rollouts interamente no-op.
        all_zero = (actions == 0).all(dim=(1, 2)).float()  # (BG,)
        rewards = rewards - 20.0 * all_zero
        metrics["all_zero_frac"] = float(all_zero.mean().item())
        return rewards, metrics

    trainer = GRPOTrainerCanonical(
        agent, reward_fn_ga,
        config=grpo_cfg,
        device=args.device,
    )

    # ---- Resume? ----
    start_epoch = 0
    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(args.resume)
        logger.info(f"Resuming from {args.resume}")
        meta = load_training_checkpoint(
            args.resume, agent=agent, ref_policy=trainer.ref_policy,
            grpo_config=grpo_cfg,
            map_location=args.device,
            strict_config=False
        )
        start_epoch = int(meta["epoch"])
        trainer._step_count = int(meta["step_count"])
        logger.info(f"Resumed epoch {start_epoch}, step {trainer._step_count}.")

    # ---- Diagnostics setup (build ONCE, before loop). ----
    diag_seeds = seed_boards[:args.diagnostic_samples]
    dumper = None
    if args.diagnostic_freq > 0:
        from nf_grpo.utils.diagnostics import DiagnosticDumper
        from ppo_grpo.data.integer import IntegerStatePreprocessor
        preprocessor = IntegerStatePreprocessor(config)
        from ppo_grpo.vect_env import VectorizedEnvironment
        from torch.utils.tensorboard import SummaryWriter
        import tempfile
        diag_env = VectorizedEnvironment(config, device=args.device)
        dumper = DiagnosticDumper(
            agent=agent, env=diag_env, preprocessor=preprocessor,
            fixed_batch=diag_seeds,
            decoder=build_decoder(config),
            output_dir=Path(args.checkpoint_dir) / "diagnostics",
            writer = SummaryWriter(log_dir=tempfile.mkdtemp(prefix="grpo_ga_dummy_")),
            max_gaps=getattr(config, "MAX_GAPS_PER_POS", 5),
            padding_idx=getattr(config, "PADDING_TOKEN", 0),
            logger=logger,
        )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting GA training: epochs {start_epoch}..{args.max_epoch}")
    steps_per_epoch = 1250
    RESET_POP_EVERY = 9999

    for epoch in range(start_epoch, args.max_epoch):
        # Reset popolazione (solo a inizio epoca, salta ep 0).
        if epoch > 0 and epoch % RESET_POP_EVERY == 0:
            ga_env.population = []
            for _ in range(args.population_size):
                src = ga_env.rng.choice(ga_env._seed_pool)
                ga_env.population.append([list(row) for row in src])
            ga_env._cached_scores = [_board_sp_score(b) for b in ga_env.population]
            ga_env._baseline_scores = list(ga_env._cached_scores)
            ga_env._picks_since_gain = [0] * len(ga_env.population)
            logger.info(f"Population reset at epoch {epoch}")

        epoch_start = time.time()
        running = {
            "loss": 0.0, "policy": 0.0, "kl": 0.0,
            "reward_mean": 0.0, "delta_sp_mean": 0.0,
            "improvements_pct": 0.0,
            "population_sp_mean": 0.0, "population_sp_max": 0.0,
        }
        n_batches = 0

        for step in range(steps_per_epoch):
            state = ga_env.reset_state(args.batch_size)
            metrics = trainer.train_step(state)

            metrics_d = metrics.as_dict()
            running["loss"] += metrics_d.get("loss", 0.0)
            running["policy"] += metrics_d.get("policy_loss", 0.0)
            running["kl"] += metrics_d.get("kl_loss", 0.0)
            running["reward_mean"] += metrics_d.get("avg_reward", 0.0)
            running["delta_sp_mean"] += metrics_d.get("delta_sp_mean", 0.0)
            running["improvements_pct"] += metrics_d.get("improvements_pct", 0.0)
            running["population_sp_mean"] += metrics_d.get("population_sp_mean", 0.0)
            running["commits"] = running.get("commits", 0.0) + metrics_d.get("commits_per_step", 0.0)
            running["population_sp_max"] += metrics_d.get("population_sp_max", 0.0)
            n_batches += 1

        dt = time.time() - epoch_start
        avgs = {k: v / max(1, n_batches) for k, v in running.items()}
        logger.info(
            f"[GA ep{epoch + 1:>2d}/{args.max_epoch}]  "
            f"[{dt:5.1f}s | {n_batches} steps]  "
            f"loss={avgs['loss']:+.4f}  "
            f"reward={avgs['reward_mean']:+.2f}  "
            f"deltaSP={avgs['delta_sp_mean']:+.2f}  "
            f"improv%={avgs['improvements_pct']:.1f}  "
            f"commits/step={running.get('commits', 0) / max(1, n_batches):.1f}/{args.batch_size}  "
            f"popSP_mean={avgs['population_sp_mean']:+.1f}  "
            f"popSP_max={avgs['population_sp_max']:+.1f}"
        )

        # Diagnostic dump.
        if dumper is not None and (epoch + 1) % args.diagnostic_freq == 0:
            try:
                dumper.dump(epoch=epoch + 1)
            except Exception as e:
                logger.warning(f"Diagnostic failed: {e}")

        # Periodic checkpoint.
        if (epoch + 1) % args.ckpt_freq == 0:
            ckpt_path = ckpt_dir / f"checkpoint_ep{epoch + 1}_GA_GRPO.pt"
            save_training_checkpoint(
                str(ckpt_path),
                agent=agent, ref_policy=trainer.ref_policy,
                step_count=trainer._step_count, epoch=epoch + 1,
                grpo_config=grpo_cfg,
            )
            logger.info(f"Saved checkpoint: {ckpt_path}")

    # Final.
    final = ckpt_dir / "final_GA_GRPO.pt"
    save_training_checkpoint(
        str(final),
        agent=agent, ref_policy=trainer.ref_policy,
        step_count=trainer._step_count, epoch=args.max_epoch,
        grpo_config=grpo_cfg,
    )
    logger.info(f"Training complete. Final: {final}")


if __name__ == "__main__":
    main()