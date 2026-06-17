"""
Diagnostic utilities for nf_grpo training.

Saves human-readable alignments during training so you can visually
inspect whether the policy is learning a real alignment strategy or
has collapsed on a trivial constant action (e.g., "always 0 gaps").

Key design choice: a FIXED batch is used for every diagnostic dump,
selected deterministically at the beginning of training. This way the
FASTA files across epochs show the SAME sub-boards aligned by
increasingly-trained policies, which lets you track evolution at a
glance.

Output layout
-------------
<checkpoint_dir>/diagnostics/epoch_<N>/
    raw_input.fasta       # original sequences (pre-sanitize)
    alignments.fasta      # alignments produced by the current policy
    summary.json          # metrics per-sample + aggregated

Also logs each alignment as TensorBoard text under
`diagnostics/alignment_<i>` for inline visualization.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch


# --------------------------------------------------------------------- #
# Encoding / Decoding                                                   #
# --------------------------------------------------------------------- #
def build_decoder(config: Any) -> dict[int, str]:
    """
    Build the int -> char decoder from the project config.

    Prefers `NUCLEOTIDE_DECODING` if present, otherwise inverts
    `NUCLEOTIDES_MAP`. Uses 'X' for unknown integer values.
    """
    if hasattr(config, "NUCLEOTIDE_DECODING"):
        decoder = dict(config.NUCLEOTIDE_DECODING)
    elif hasattr(config, "NUCLEOTIDES_MAP"):
        # Invert the map. Duplicates (e.g., 'a' and 'A' both -> 1) are
        # OK because any valid mapping to the uppercase char is enough.
        decoder = {}
        for ch, i in config.NUCLEOTIDES_MAP.items():
            if ch.isupper() or ch == "-":
                decoder[i] = ch
    else:
        raise ValueError(
            "config must expose NUCLEOTIDE_DECODING or NUCLEOTIDES_MAP"
        )
    return decoder


def decode_sequence(
    int_seq: list[int] | torch.Tensor,
    decoder: dict[int, str],
    strip_padding: bool = True,
    padding_idx: int = 0,
) -> str:
    """Convert a 1D integer tensor/list into a character string."""
    if isinstance(int_seq, torch.Tensor):
        int_seq = int_seq.tolist()
    chars = [decoder.get(int(x), "X") for x in int_seq]
    s = "".join(chars)
    if strip_padding:
        # Trim trailing padding only. Keep internal padding visible
        # (it would indicate a real bug if it occurred).
        pad_char = decoder.get(padding_idx, "P")
        s = s.rstrip(pad_char)
    return s


# --------------------------------------------------------------------- #
# FASTA / JSON writers                                                  #
# --------------------------------------------------------------------- #
def write_fasta(
    path: Path,
    records: list[tuple[str, str]],
    width: int = 60,
) -> None:
    """
    Write a list of (header, sequence) tuples to a FASTA file.

    Each sequence is wrapped at `width` columns for readability in
    standard MSA viewers.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for start in range(0, len(seq), width):
                f.write(seq[start:start + width] + "\n")


def action_histogram(actions_1d: torch.Tensor, max_gaps: int) -> dict[int, int]:
    """Count how many slots received each gap count (0..max_gaps)."""
    actions_list = actions_1d.flatten().tolist()
    counts = Counter(int(a) for a in actions_list)
    # Ensure all bins are present in the output, even if zero.
    return {i: int(counts.get(i, 0)) for i in range(max_gaps + 1)}


def empirical_entropy(actions_1d: torch.Tensor, max_gaps: int) -> float:
    """
    Shannon entropy of the empirical action distribution, in nats.

    A degenerate policy (constant action) yields entropy=0.
    A uniform policy yields entropy=log(max_gaps+1) ~ 1.79 for max_gaps=5.
    """
    counts = action_histogram(actions_1d, max_gaps)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    import math
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    return h


# --------------------------------------------------------------------- #
# Diagnostic runner                                                     #
# --------------------------------------------------------------------- #
class DiagnosticDumper:
    """
    Periodic diagnostic writer.

    Holds a fixed reference batch (selected at construction time) and,
    on request, runs the policy in both deterministic and stochastic
    modes on that batch, writes FASTA + JSON to disk, and emits
    TensorBoard text events.

    Usage:

        dumper = DiagnosticDumper(
            agent=agent, env=env, preprocessor=preprocessor,
            fixed_batch=<list of raw sub-boards>,
            decoder=build_decoder(config),
            output_dir=Path("./weights/nf_grpo/diagnostics"),
            writer=writer,  # TensorBoard SummaryWriter or _NullWriter
            max_gaps=config.MAX_GAPS_PER_POS,
            padding_idx=config.PADDING_TOKEN,
        )

        # At end of epoch N:
        dumper.dump(epoch=N)
    """

    def __init__(
        self,
        *,
        agent,
        env,
        preprocessor,
        fixed_batch: list,
        decoder: dict[int, str],
        output_dir: Path,
        writer,
        max_gaps: int,
        padding_idx: int = 0,
        logger=None,
    ):
        self.agent = agent
        self.env = env
        self.preprocessor = preprocessor
        self.fixed_batch = fixed_batch
        self.decoder = decoder
        self.output_dir = Path(output_dir)
        self.writer = writer
        self.max_gaps = max_gaps
        self.padding_idx = padding_idx
        self.logger = logger
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Public entry-point                                                  #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def dump(self, epoch: int) -> dict[str, Any]:
        """
        Run the policy on the fixed batch, write all diagnostic files
        for this epoch, and return an in-memory summary dict.
        """
        epoch_dir = self.output_dir / f"epoch_{epoch:03d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)

        # 1. Preprocess the fixed batch (same as training path).
        state = self.preprocessor(self.fixed_batch, sanitize=True)
        device = next(self.agent.actor.parameters()).device
        state = state.to(device)
        mask = self.agent.build_mask(state)

        # 2. Sample stochastically and take mode deterministically.
        dist = self.agent.actor.get_distribution(state, mask=mask)
        actions_stoch = dist.sample()
        actions_det = dist.mode

        # 3. Evaluate both via env to get rewards/metrics.
        rewards_stoch, metrics_stoch = self.env.evaluate_batch(
            state, actions_stoch
        )
        rewards_det, metrics_det = self.env.evaluate_batch(
            state, actions_det
        )

        # 4. Reconstruct alignments for both modes.
        aligned_stoch = self.env.reconstruct_alignment(state, actions_stoch)
        aligned_det = self.env.reconstruct_alignment(state, actions_det)

        # 5. Write files & collect summary.
        raw_records = self._collect_raw_records()
        aligned_det_records = self._collect_aligned_records(
            aligned_det, prefix="det"
        )
        aligned_stoch_records = self._collect_aligned_records(
            aligned_stoch, prefix="stoch"
        )

        write_fasta(epoch_dir / "raw_input.fasta", raw_records)
        write_fasta(
            epoch_dir / "alignments_deterministic.fasta",
            aligned_det_records,
        )
        write_fasta(
            epoch_dir / "alignments_stochastic.fasta",
            aligned_stoch_records,
        )

        summary = self._build_summary(
            epoch=epoch,
            actions_det=actions_det,
            actions_stoch=actions_stoch,
            rewards_det=rewards_det,
            rewards_stoch=rewards_stoch,
            metrics_det=metrics_det,
            metrics_stoch=metrics_stoch,
        )
        (epoch_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

        # 6. TensorBoard text events.
        self._write_tb_text(
            epoch=epoch,
            raw_records=raw_records,
            aligned_det_records=aligned_det_records,
            summary=summary,
        )

        # 7. Console summary (brief).
        if self.logger is not None:
            self._log_brief_summary(epoch, summary)

        return summary

    # ------------------------------------------------------------------ #
    # Internals                                                           #
    # ------------------------------------------------------------------ #
    def _collect_raw_records(self) -> list[tuple[str, str]]:
        """Turn the fixed_batch into FASTA records."""
        records = []
        # `fixed_batch` is a list of sub-boards; each is a list of rows.
        # We extract sequences via the preprocessor's internal logic to
        # stay agnostic to input type (MSAAlignment / list / tensor).
        raw_lists = self.preprocessor._extract_raw(self.fixed_batch)
        for board_idx, board in enumerate(raw_lists):
            for row_idx, seq in enumerate(board):
                header = f"board_{board_idx:03d}_row_{row_idx}"
                records.append((header, decode_sequence(
                    seq, self.decoder,
                    strip_padding=True,
                    padding_idx=self.padding_idx,
                )))
        return records

    def _collect_aligned_records(
        self, aligned_tensor: torch.Tensor, prefix: str,
    ) -> list[tuple[str, str]]:
        """Turn a (B, R, L') aligned tensor into FASTA records."""
        B, R, L = aligned_tensor.shape
        records = []
        for b in range(B):
            for r in range(R):
                header = f"{prefix}_board_{b:03d}_row_{r}"
                records.append((header, decode_sequence(
                    aligned_tensor[b, r],
                    self.decoder,
                    strip_padding=False,  # keep full aligned length
                    padding_idx=self.padding_idx,
                )))
        return records

    def _build_summary(
        self, *,
        epoch: int,
        actions_det: torch.Tensor,
        actions_stoch: torch.Tensor,
        rewards_det: torch.Tensor,
        rewards_stoch: torch.Tensor,
        metrics_det: dict[str, float],
        metrics_stoch: dict[str, float],
    ) -> dict[str, Any]:
        """Aggregate diagnostics into a JSON-serializable dict."""
        B = actions_det.shape[0]
        per_sample = []
        for b in range(B):
            per_sample.append({
                "board_idx": b,
                "reward_deterministic": float(rewards_det[b].item()),
                "reward_stochastic": float(rewards_stoch[b].item()),
                "action_histogram_deterministic": action_histogram(
                    actions_det[b], self.max_gaps
                ),
                "action_histogram_stochastic": action_histogram(
                    actions_stoch[b], self.max_gaps
                ),
                "empirical_entropy_deterministic": empirical_entropy(
                    actions_det[b], self.max_gaps
                ),
                "empirical_entropy_stochastic": empirical_entropy(
                    actions_stoch[b], self.max_gaps
                ),
            })

        return {
            "epoch": int(epoch),
            "batch_size": int(B),
            "max_gaps": int(self.max_gaps),
            "deterministic": {
                "avg_reward": float(rewards_det.mean().item()),
                "min_reward": float(rewards_det.min().item()),
                "max_reward": float(rewards_det.max().item()),
                "avg_entropy": sum(
                    s["empirical_entropy_deterministic"] for s in per_sample
                ) / max(1, len(per_sample)),
                "global_action_histogram": action_histogram(
                    actions_det.flatten(), self.max_gaps
                ),
                "env_metrics": {k: float(v) for k, v in metrics_det.items()},
            },
            "stochastic": {
                "avg_reward": float(rewards_stoch.mean().item()),
                "min_reward": float(rewards_stoch.min().item()),
                "max_reward": float(rewards_stoch.max().item()),
                "avg_entropy": sum(
                    s["empirical_entropy_stochastic"] for s in per_sample
                ) / max(1, len(per_sample)),
                "global_action_histogram": action_histogram(
                    actions_stoch.flatten(), self.max_gaps
                ),
                "env_metrics": {k: float(v) for k, v in metrics_stoch.items()},
            },
            "per_sample": per_sample,
        }

    def _write_tb_text(
        self, *,
        epoch: int,
        raw_records: list[tuple[str, str]],
        aligned_det_records: list[tuple[str, str]],
        summary: dict[str, Any],
    ) -> None:
        """Emit TensorBoard text events for inline visualization."""
        # Format each alignment as a monospace code block. TB renders
        # Markdown, so ```text fences work.
        n_boards = summary["batch_size"]
        rows_per_board = len(aligned_det_records) // n_boards
        for b in range(min(n_boards, 5)):  # cap at 5 boards for TB clarity
            start = b * rows_per_board
            block = [
                f"### Board {b} @ epoch {epoch}",
                f"Reward (det): {summary['per_sample'][b]['reward_deterministic']:.2f}",
                f"Action histogram (det): "
                f"{summary['per_sample'][b]['action_histogram_deterministic']}",
                "",
                "```",
            ]
            # Raw sequences.
            block.append("# RAW INPUT")
            for hdr, seq in raw_records[start:start + rows_per_board]:
                block.append(f">{hdr}")
                block.append(seq)
            block.append("")
            # Aligned sequences.
            block.append("# DETERMINISTIC ALIGNMENT")
            for hdr, seq in aligned_det_records[start:start + rows_per_board]:
                block.append(f">{hdr}")
                block.append(seq)
            block.append("```")
            self.writer.add_text(
                f"diagnostics/alignment_board_{b}",
                "\n".join(block),
                global_step=epoch,
            )

        # Aggregated scalar panel for quick reference.
        self.writer.add_scalar(
            "diagnostics/det_avg_reward",
            summary["deterministic"]["avg_reward"], epoch,
        )
        self.writer.add_scalar(
            "diagnostics/det_avg_entropy",
            summary["deterministic"]["avg_entropy"], epoch,
        )
        self.writer.add_scalar(
            "diagnostics/stoch_avg_reward",
            summary["stochastic"]["avg_reward"], epoch,
        )
        self.writer.add_scalar(
            "diagnostics/stoch_avg_entropy",
            summary["stochastic"]["avg_entropy"], epoch,
        )

    def _log_brief_summary(self, epoch: int, summary: dict[str, Any]) -> None:
        """One-line console summary of the diagnostic dump."""
        d = summary["deterministic"]
        s = summary["stochastic"]
        self.logger.info(
            f"[DIAG ep{epoch}]  "
            f"det: r={d['avg_reward']:+.2f} H={d['avg_entropy']:.3f}  "
            f"stoch: r={s['avg_reward']:+.2f} H={s['avg_entropy']:.3f}  "
            f"action_hist(det)={d['global_action_histogram']}"
        )