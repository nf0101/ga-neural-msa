"""
Build the warm-start supervised dataset from the reference alignments
already stored in an HDF5 file (key "alignments"), without running MUSCLE.

Each board of the source file is an alignment (rows with gap tokens).
For every row:
    state[r]  = the row's residues (gaps and padding removed), right-padded
                with PADDING_TOKEN to length L  -> same format the GRPO
                phase produces with IntegerStatePreprocessor(sanitize=True)
    target[r] = gap_counts with the SAME convention as NFGRPOEnvironment:
                target[r][i] = number of gaps inserted BEFORE residue i.
                Trailing gaps are dropped (the environment pads with gaps
                anyway); runs longer than MAX_GAPS_PER_POS are clipped.

The output layout is identical to build_warmstart_dataset.py, so it is
read by WarmStartDataset and train_warmstart_then_grpo.py unchanged:
    /states   (N, R, L) uint8
    /targets  (N, R, L) uint8
    attrs: max_gaps, n_original, n_kept, n_clip_boards,
           total_clip_positions, source_dataset, teacher, holdout_last

Held-out: by default the LAST 500 boards are excluded, so that
`eval_checkpoint.py --dataset-path <same file>` (which evaluates the last
500 boards by default) measures the SFT policy on boards it never imitated.

Unlike build_warmstart_dataset.py, boards whose reference alignment has no
gaps are KEPT by default: dropping them teaches the policy that a gap is
always needed. Use --drop-zero-gap to reproduce the old behaviour.

Usage (from the repo root):
    python -m nf_grpo.data.build_warmstart_from_reference \\
        --dataset-path datasets/fasta_files/mixed_3x30.h5 \\
        --output-path datasets/fasta_files/mixed_3x30_warmstart.h5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

import config as project_config

GAP = int(getattr(project_config, "GAP_TOKEN", 5))
PAD = int(getattr(project_config, "PADDING_TOKEN", 0))
MAX_GAPS = int(getattr(project_config, "MAX_GAPS_PER_POS", 5))


def row_to_state_target(row: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Aligned row -> (state, target, n_clipped). Convention: gaps BEFORE residue."""
    state = np.full(L, PAD, dtype=np.uint8)
    target = np.zeros(L, dtype=np.uint8)
    n_clipped = 0
    idx = 0
    gap_run = 0
    for tok in row.tolist():
        if tok == GAP:
            gap_run += 1
        elif tok == PAD:
            continue                      # padding is not a residue
        else:
            if gap_run > MAX_GAPS:
                n_clipped += 1
            state[idx] = tok
            target[idx] = min(gap_run, MAX_GAPS)
            gap_run = 0
            idx += 1
    # trailing gap_run dropped on purpose
    return state, target, n_clipped


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", required=True,
                   help="Source HDF5 with /alignments (N, R, L).")
    p.add_argument("--output-path", required=True)
    p.add_argument("--holdout-last", type=int, default=500,
                   help="Exclude the last N boards (eval set). 0 = use all.")
    p.add_argument("--drop-zero-gap", action="store_true",
                   help="Skip boards whose reference alignment has no gaps.")
    return p.parse_args()


def main():
    args = parse_args()
    with h5py.File(args.dataset_path, "r") as hf:
        boards = hf["alignments"][...]
    n_total, R, L = boards.shape
    n_use = n_total - max(0, args.holdout_last)
    if n_use <= 0:
        raise ValueError("holdout-last >= number of boards")

    states, targets = [], []
    n_zero_gap = n_clip_boards = total_clip = 0
    for b in range(n_use):
        board = boards[b]
        st = np.zeros((R, L), dtype=np.uint8)
        tg = np.zeros((R, L), dtype=np.uint8)
        clip_b = 0
        for r in range(R):
            st[r], tg[r], c = row_to_state_target(board[r], L)
            clip_b += c
        if not (board == GAP).any():
            n_zero_gap += 1
            if args.drop_zero_gap:
                continue
        if clip_b:
            n_clip_boards += 1
            total_clip += clip_b
        states.append(st)
        targets.append(tg)

    states_arr, targets_arr = np.stack(states), np.stack(targets)
    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as hf:
        hf.create_dataset("states", data=states_arr, compression="gzip")
        hf.create_dataset("targets", data=targets_arr, compression="gzip")
        hf.attrs["max_gaps"] = MAX_GAPS
        hf.attrs["n_original"] = int(n_use)
        hf.attrs["n_kept"] = int(len(states))
        hf.attrs["n_clip_boards"] = int(n_clip_boards)
        hf.attrs["total_clip_positions"] = int(total_clip)
        hf.attrs["source_dataset"] = str(args.dataset_path)
        hf.attrs["teacher"] = "reference_alignment"
        hf.attrs["holdout_last"] = int(args.holdout_last)

    print(f"Sorgente: {n_total} board {R}x{L}; usate {n_use} "
          f"(ultime {args.holdout_last} escluse)")
    print(f"  board senza gap nel riferimento: {n_zero_gap} "
          f"({'escluse' if args.drop_zero_gap else 'tenute'})")
    print(f"  board con run di gap > {MAX_GAPS} (troncati): {n_clip_boards} "
          f"({total_clip} posizioni)")
    print(f"Scritte {len(states)} board in {out}")


if __name__ == "__main__":
    main()