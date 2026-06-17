"""
Training entry-point for the soft Smith-Waterman MSA pipeline (Phase B).

Adds vs previous version:
    --freeze-backbone      Freeze MUSCLE-warmstarted backbone (recommended).
    --lr-backbone <lr>     Per-group LR (lower than aggregator).
    Integer SP diagnostic  True SP score (project scoring) of hard alignment.
    Embedding stats        Mean/max variance + random-pair cosine; detects
                           backbone collapse.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from itertools import combinations
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import config as project_config

from ppo_grpo.data.integer import IntegerStatePreprocessor

from nf_grpo.agent.backbone.msa_transformer import MSATransformerBackbone
from nf_grpo.ssw.aggregator import MSAPairwiseAggregator
from nf_grpo.ssw.soft_sw import hard_nw_align, reconstruct_aligned_pair
from nf_grpo.trainer.ssw_trainer import SSWConfig, SSWTrainer
from nf_grpo.utils.diagnostics import build_decoder, decode_sequence


# --------------------------------------------------------------------- #
def build_logger() -> logging.Logger:
    logger = logging.getLogger("nf_grpo.train_ssw")
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s %(message)s", datefmt="%H:%M:%S",
        ))
        logger.addHandler(h)
    logger.setLevel(logging.INFO)
    return logger


# --------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", type=str, required=True)
    p.add_argument("--max-epoch", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-backbone", type=float, default=None,
                   help="Override LR for backbone params. Use when NOT freezing.")
    p.add_argument("--freeze-backbone", action="store_true",
                   help="Freeze backbone (recommended after MUSCLE warmstart).")
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--tau-start", type=float, default=3.0)
    p.add_argument("--tau-end", type=float, default=0.3)
    p.add_argument("--d-model", type=int,
                   default=getattr(project_config, "D_MODEL", 128))
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--d-proj", type=int, default=None)
    p.add_argument("--gap-open", type=float, default=4.0)
    p.add_argument("--gap-extend", type=float, default=1.0)
    p.add_argument("--resume-warmstart", type=str, default=None)
    p.add_argument("--diagnostic-freq", type=int, default=5)
    p.add_argument("--diagnostic-samples", type=int, default=8)
    p.add_argument("--diagnostic-eval-tau", type=float, default=0.1)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--diagnostic-dataset", type=str, default=None,
                   help="HDF5 file used ONLY for diagnostics. "
                        "If None, uses --dataset-path.")
    p.add_argument("--checkpoint-dir", type=str, default="weights/ssw")
    p.add_argument("--ckpt-freq", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--contrastive-margin", type=float, default=10.0,
                   help="Margin in soft-SP units for the contrastive loss.")
    return p.parse_args()


# --------------------------------------------------------------------- #
def load_backbone_from_warmstart(backbone, ckpt_path, device, logger):
    ckpt = torch.load(ckpt_path, map_location=device)
    if "actor_state_dict" not in ckpt:
        raise KeyError(f"No 'actor_state_dict' in {ckpt_path!r}")
    actor_sd = ckpt["actor_state_dict"]
    pre = "backbone."
    bb_sd = {k[len(pre):]: v for k, v in actor_sd.items() if k.startswith(pre)}
    if not bb_sd:
        raise RuntimeError("No backbone-prefixed keys found.")
    missing, unexpected = backbone.load_state_dict(bb_sd, strict=False)
    logger.info(
        f"Warmstart loaded. matched={len(bb_sd)-len(missing)}, "
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )


# --------------------------------------------------------------------- #
_GAP_CHAR = "-"


def _integer_sp_pair(ax: str, ay: str,
                     match_reward: float, mismatch_penalty: float,
                     gap_penalty: float) -> float:
    """Project-style SP score for one gapped pairwise alignment."""
    score = 0.0
    for cx, cy in zip(ax, ay):
        if cx == _GAP_CHAR or cy == _GAP_CHAR:
            score += gap_penalty
        elif cx == cy:
            score += match_reward
        else:
            score += mismatch_penalty
    return score


def _write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for s in range(0, len(seq), 60):
                f.write(seq[s:s + 60] + "\n")


# --------------------------------------------------------------------- #
def run_diagnostic(
    trainer, fixed_state, fixed_raw, epoch, output_dir, decoder,
    padding_idx, eval_tau, logger,
    match_reward: float, mismatch_penalty: float, gap_penalty: float,
):
    """
    Writes:
        diagnostics/epoch_<N>/raw_input.fasta
        diagnostics/epoch_<N>/alignments.fasta  (hard NW per pair)
        diagnostics/epoch_<N>/summary.json      (soft + integer SP +
                                                  embedding-collapse metrics)
    """
    epoch_dir = output_dir / f"epoch_{epoch:03d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)

    metrics = trainer.evaluate(fixed_state, tau=eval_tau)

    with torch.no_grad():
        embeddings = trainer.backbone(fixed_state.to(trainer.device))
        sp_score, pairwise = trainer.aggregator(
            embeddings, tau=eval_tau, return_pairwise=True,
        )
        # Discriminability check: how much do diagonal cells of the
        # similarity matrix exceed off-diagonal cells? If this is
        # smaller than gap_open, no gap will ever be opened.
        sim_test = trainer.aggregator.similarity(
            embeddings[:, 0], embeddings[:, 1]
        )  # (B, L, L)
        sim_diag = sim_test.diagonal(dim1=-2, dim2=-1)  # (B, L)
        diag_mean = float(sim_diag.mean().item())
        off_mean = float(
            (sim_test.sum() - sim_diag.sum()).item()
            / (sim_test.numel() - sim_diag.numel())
        )
        discrim = diag_mean - off_mean

    # ---- Embedding collapse detector. ----
    # Healthy: var > 1e-2, random_cos near 0. Collapsed: var ~0, cos ~1.
    with torch.no_grad():
        emb_flat = embeddings.reshape(-1, embeddings.shape[-1])
        var_per_dim = emb_flat.var(dim=0)
        emb_var_mean = float(var_per_dim.mean().item())
        emb_var_max = float(var_per_dim.max().item())
        norm_emb = torch.nn.functional.normalize(emb_flat, dim=-1)
        n = min(256, norm_emb.shape[0])
        ia = torch.randperm(norm_emb.shape[0])[:n]
        ib = torch.randperm(norm_emb.shape[0])[:n]
        cos_random = float((norm_emb[ia] * norm_emb[ib]).sum(-1).mean().item())

    sp_per_sample = sp_score.cpu().tolist()
    pairwise_per_sample = pairwise.cpu().tolist()

    B, R, L = fixed_state.shape
    raw_seqs = [
        [decode_sequence(fixed_state[b, r], decoder,
                         strip_padding=True, padding_idx=padding_idx)
         for r in range(R)]
        for b in range(B)
    ]

    raw_fasta = epoch_dir / "raw_input.fasta"
    if not raw_fasta.exists():
        recs = [(f"board_{b:03d}_row_{r}", raw_seqs[b][r])
                for b in range(B) for r in range(R)]
        _write_fasta(raw_fasta, recs)

    pairs = list(combinations(range(R), 2))
    align_records: list[tuple[str, str]] = []
    align_meta: list[dict] = []
    integer_sp_per_board = [0.0] * B

    with torch.no_grad():
        for pair_idx, (i, j) in enumerate(pairs):
            sim_ij = trainer.aggregator.similarity(
                embeddings[:, i], embeddings[:, j]
            )
            hard_scores, ops_per_b = hard_nw_align(
                sim_ij,
                gap_open=trainer.aggregator.gap_open,
                gap_extend=trainer.aggregator.gap_extend,
            )
            hard_scores_l = hard_scores.tolist()

            for b in range(B):
                seq_x, seq_y = raw_seqs[b][i], raw_seqs[b][j]
                ops_f = []
                ix = iy = 0
                for op, m in ops_per_b[b]:
                    if op == 0 and ix < len(seq_x) and iy < len(seq_y):
                        ops_f.append((op, m)); ix += 1; iy += 1
                    elif op == 1 and ix < len(seq_x):
                        ops_f.append((op, m)); ix += 1
                    elif op == 2 and iy < len(seq_y):
                        ops_f.append((op, m)); iy += 1
                while ix < len(seq_x): ops_f.append((1, 0)); ix += 1
                while iy < len(seq_y): ops_f.append((2, 0)); iy += 1

                ax, ay = reconstruct_aligned_pair(seq_x, seq_y, ops_f)
                int_sp_pair = _integer_sp_pair(
                    ax, ay, match_reward, mismatch_penalty, gap_penalty
                )
                integer_sp_per_board[b] += int_sp_pair

                tag = f"board_{b:03d}_pair_{i}-{j}"
                align_records.append((f"{tag}_row_{i}", ax))
                align_records.append((f"{tag}_row_{j}", ay))
                align_meta.append({
                    "board_idx": b, "pair": [i, j],
                    "soft_nw_score": float(pairwise_per_sample[b][pair_idx]),
                    "hard_nw_score": float(hard_scores_l[b]),
                    "integer_sp_pair": float(int_sp_pair),
                    "alignment_length": len(ax),
                    "n_gaps_x": ax.count("-"),
                    "n_gaps_y": ay.count("-"),
                })

    _write_fasta(epoch_dir / "alignments.fasta", align_records)

    summary = {
        "epoch": int(epoch), "eval_tau": float(eval_tau),
        "batch_size": int(B),
        "soft_sp_avg": float(metrics["avg_score"]),
        "soft_sp_min": float(metrics["min_score"]),
        "soft_sp_max": float(metrics["max_score"]),
        "integer_sp_avg": sum(integer_sp_per_board) / max(1, B),
        "integer_sp_min": min(integer_sp_per_board) if integer_sp_per_board else 0,
        "integer_sp_max": max(integer_sp_per_board) if integer_sp_per_board else 0,
        "embedding_var_mean": emb_var_mean,
        "embedding_var_max": emb_var_max,
        "embedding_random_cosine": cos_random,
        "sim_diag_mean": diag_mean,
        "sim_off_mean": off_mean,
        "sim_discriminability": discrim,
        "current_training_tau": float(trainer.current_tau),
        "scoring_used": {
            "match_reward": match_reward,
            "mismatch_penalty": mismatch_penalty,
            "gap_penalty": gap_penalty,
        },
        "per_sample": [
            {
                "board_idx": b,
                "soft_sp": sp_per_sample[b],
                "integer_sp": integer_sp_per_board[b],
                "pairwise_soft": pairwise_per_sample[b],
            } for b in range(B)
        ],
        "alignments": align_meta,
    }
    (epoch_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    logger.info(
        f"[DIAG ep{epoch}]  soft_sp={metrics['avg_score']:+.2f}  "
        f"INT_SP={summary['integer_sp_avg']:+.1f} "
        f"(min={summary['integer_sp_min']:+.1f}, max={summary['integer_sp_max']:+.1f})  "
        f"emb_var={emb_var_mean:.4f}  rand_cos={cos_random:+.3f}  "
        f"discrim={discrim:+.3f} (gap_open={trainer.aggregator.gap_open})  "
        f"train_tau={trainer.current_tau:.3f}"
    )


# --------------------------------------------------------------------- #
def main():
    args = parse_args()
    logger = build_logger()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    logger.info(f"Device: {args.device}")
    logger.info(f"Checkpoint dir: {args.checkpoint_dir}")
    logger.info(f"Dataset: {args.dataset_path}")

    vocab_size = getattr(project_config, "VOCAB_SIZE", 7)
    padding_idx = getattr(project_config, "PADDING_TOKEN", 0)
    max_len = getattr(project_config, "AGENT_WINDOW_COLUMN", 30) + 16
    num_rows = getattr(project_config, "AGENT_WINDOW_ROW", 3)

    backbone = MSATransformerBackbone(
        vocab_size=vocab_size + 1, num_rows=num_rows, max_len=max_len,
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        d_ff=args.d_ff, dropout=args.dropout, padding_idx=padding_idx,
    )
    n_backbone = sum(p.numel() for p in backbone.parameters())
    logger.info(f"Backbone parameters: {n_backbone:,}")

    if args.resume_warmstart:
        load_backbone_from_warmstart(backbone, args.resume_warmstart,
                                     args.device, logger)
    else:
        logger.info("Backbone starting from random initialization.")

    if args.freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False
        backbone.eval()
        logger.info("Backbone FROZEN.")

    aggregator = MSAPairwiseAggregator(
        d_in=args.d_model, d_proj=args.d_proj,
        gap_open=args.gap_open, gap_extend=args.gap_extend,
    )
    n_agg = sum(p.numel() for p in aggregator.parameters())
    logger.info(f"Aggregator parameters: {n_agg:,}")

    trainer = SSWTrainer(
        backbone=backbone, aggregator=aggregator,
        config=SSWConfig(
            lr=args.lr, grad_clip_norm=args.grad_clip_norm,
            weight_decay=args.weight_decay,
            tau_start=args.tau_start, tau_end=args.tau_end,
            contrastive_margin=args.contrastive_margin,
        ),
        device=args.device,
    )

    # Optimizer override: per-group LR or aggregator-only.
    if args.freeze_backbone:
        trainer.optimizer = torch.optim.AdamW(
            [p for p in aggregator.parameters() if p.requires_grad],
            lr=args.lr, weight_decay=args.weight_decay,
        )
        logger.info("Optimizer: aggregator-only.")
    elif args.lr_backbone is not None:
        trainer.optimizer = torch.optim.AdamW([
            {"params": list(backbone.parameters()),  "lr": args.lr_backbone},
            {"params": list(aggregator.parameters()), "lr": args.lr},
        ], weight_decay=args.weight_decay)
        logger.info(
            f"Per-group LR: backbone={args.lr_backbone}, aggregator={args.lr}"
        )

    try:
        from dataset_module import MSADataset
    except ImportError:
        logger.error("Cannot import dataset_module.MSADataset.")
        sys.exit(1)
    dataset = MSADataset(args.dataset_path)
    logger.info(f"Dataset loaded: {len(dataset)} boards")

    def identity_collate(batch): return batch

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, collate_fn=identity_collate)
    preprocessor = IntegerStatePreprocessor(project_config, device=args.device)

    fixed_state = fixed_raw = None
    if args.diagnostic_freq > 0:
        diag_source = args.diagnostic_dataset or args.dataset_path
        from dataset_module import MSADataset
        diag_dataset = MSADataset(diag_source)
        diag_loader = DataLoader(
            diag_dataset, batch_size=args.diagnostic_samples,
            shuffle=False, num_workers=0, collate_fn=identity_collate,
        )
        fixed_raw = next(iter(diag_loader))
        fixed_state = preprocessor(fixed_raw, sanitize=True)
        logger.info(
            f"Diagnostics: every {args.diagnostic_freq} ep, "
            f"{fixed_state.shape[0]} samples from {diag_source}, "
            f"tau={args.diagnostic_eval_tau}"
        )

    ckpt_dir = Path(args.checkpoint_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = ckpt_dir / "diagnostics"
    decoder = build_decoder(project_config)

    match_reward = float(getattr(project_config, "MATCH_REWARD", 1.0))
    mismatch_penalty = float(getattr(project_config, "MISMATCH_PENALTY", -1.0))
    gap_penalty = float(getattr(project_config, "GAP_PENALTY", -2.0))
    logger.info(
        f"Integer SP: match={match_reward}, mismatch={mismatch_penalty}, "
        f"gap={gap_penalty}"
    )

    logger.info(f"Starting SSW training: {args.max_epoch} epochs")
    for epoch in range(args.max_epoch):
        current_tau = trainer.set_epoch(epoch, args.max_epoch)
        epoch_start = time.time()
        running = {"loss": 0.0, "avg_score": 0.0, "min_score": 0.0,
                   "max_score": 0.0, "grad_norm": 0.0,
                   "sp_neg": 0.0, "gap": 0.0}
        n_batches = 0

        for batch in loader:
            state = preprocessor(batch, sanitize=True)
            metrics = trainer.train_step(state)
            for k in running: running[k] += metrics[k]
            n_batches += 1

        dt = time.time() - epoch_start
        avgs = {k: v / max(1, n_batches) for k, v in running.items()}
        logger.info(
            f"[SSW ep{epoch + 1:>2d}/{args.max_epoch}] [{dt:5.1f}s] "
            f"loss={avgs['loss']:+.4f} sp_pos={avgs['avg_score']:+.2f} "
            f"sp_neg={avgs['sp_neg']:+.2f} gap={avgs['gap']:+.2f} "
            f"tau={current_tau:.3f} gn={avgs['grad_norm']:.3f}"
        )

        if (fixed_state is not None and args.diagnostic_freq > 0
                and (epoch + 1) % args.diagnostic_freq == 0):
            try:
                run_diagnostic(
                    trainer=trainer, fixed_state=fixed_state,
                    fixed_raw=fixed_raw, epoch=epoch + 1,
                    output_dir=diag_dir, decoder=decoder,
                    padding_idx=padding_idx,
                    eval_tau=args.diagnostic_eval_tau, logger=logger,
                    match_reward=match_reward,
                    mismatch_penalty=mismatch_penalty,
                    gap_penalty=gap_penalty,
                )
            except Exception as e:
                logger.warning(f"Diagnostic dump failed at ep {epoch + 1}: {e}")

        if (epoch + 1) % args.ckpt_freq == 0:
            ckpt = ckpt_dir / f"ssw_ep{epoch + 1}.pt"
            torch.save({
                "backbone_state_dict": trainer.backbone.state_dict(),
                "aggregator_state_dict": trainer.aggregator.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                "epoch": epoch + 1, "current_tau": current_tau,
                "args": vars(args),
            }, ckpt)
            logger.info(f"Saved checkpoint: {ckpt}")

    final = ckpt_dir / "ssw_final.pt"
    torch.save({
        "backbone_state_dict": trainer.backbone.state_dict(),
        "aggregator_state_dict": trainer.aggregator.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "epoch": args.max_epoch, "current_tau": trainer.current_tau,
        "args": vars(args),
    }, final)
    logger.info(f"Training complete. Final: {final}")


if __name__ == "__main__":
    main()