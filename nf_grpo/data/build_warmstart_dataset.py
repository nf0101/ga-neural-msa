"""
Build the warm-start supervised dataset.

Takes the original HDF5 dataset and, for each sub-board, runs MUSCLE
to obtain a reference alignment. Converts that alignment into
`target_gap_counts` (the action vector the policy should predict to
reproduce MUSCLE's alignment).

Output HDF5 contains only boards where MUSCLE produced a non-trivial
alignment (at least one gap). Boards where MUSCLE returned the input
unchanged are filtered out — those add no supervised signal.

Usage
-----
    python -m nf_grpo.data.build_warmstart_dataset \\
        --muscle-path path/to/muscle.exe \\
        --dataset-path datasets/fasta_files/orthodb_v12/hdf5_3x30_metazoa.h5 \\
        --output-path datasets/fasta_files/orthodb_v12/hdf5_3x30_metazoa_warmstart.h5

Output HDF5 layout:
    /states         (N_kept, R, L)  uint8   original integer sequences
    /targets        (N_kept, R, L)  uint8   target gap_counts from MUSCLE
    /metadata       attrs:  muscle_version, n_original, n_kept, clip_count
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
from tqdm import tqdm

import config as project_config


# Decoder: integer -> character, sourced from config.
DECODER = project_config.NUCLEOTIDE_DECODING
PADDING_TOKEN = getattr(project_config, "PADDING_TOKEN", 0)
MAX_GAPS = getattr(project_config, "MAX_GAPS_PER_POS", 5)


# --------------------------------------------------------------------- #
# FASTA decoding/encoding                                               #
# --------------------------------------------------------------------- #
def decode_board(board_int: np.ndarray) -> list[str]:
    """Decode an (R, L) integer matrix to a list of DNA strings."""
    pad_char = DECODER.get(PADDING_TOKEN, "P")
    seqs = []
    for row in board_int:
        s = "".join(DECODER.get(int(x), "N") for x in row)
        # Trim trailing padding so MUSCLE sees clean sequences.
        s = s.rstrip(pad_char)
        seqs.append(s)
    return seqs


# --------------------------------------------------------------------- #
# MUSCLE runner                                                         #
# --------------------------------------------------------------------- #
def run_muscle(seqs: Sequence[str], muscle_path: str) -> list[str]:
    """
    Run MUSCLE on a list of sequences. Returns aligned sequences in
    the same order as the input.

    Tries v5 CLI first (-align/-output), falls back to v3.8 (-in/-out).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fa_in = tmp / "in.fasta"
        fa_out = tmp / "out.fasta"

        with open(fa_in, "w") as f:
            for i, s in enumerate(seqs):
                f.write(f">seq{i}\n{s}\n")

        # v5 syntax
        r = subprocess.run(
            [muscle_path, "-align", str(fa_in),
             "-output", str(fa_out)],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode != 0 or not fa_out.exists():
            # v3.8 fallback
            r = subprocess.run(
                [muscle_path, "-in", str(fa_in),
                 "-out", str(fa_out)],
                capture_output=True, text=True, timeout=30,
            )
            if r.returncode != 0 or not fa_out.exists():
                raise RuntimeError(f"MUSCLE failed: {r.stderr}")

        # Parse MUSCLE output FASTA
        aligned = {}
        current_header = None
        current_seq: list[str] = []
        with open(fa_out) as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if current_header is not None:
                        aligned[current_header] = "".join(current_seq)
                    current_header = line[1:]
                    current_seq = []
                else:
                    current_seq.append(line)
            if current_header is not None:
                aligned[current_header] = "".join(current_seq)

        return [aligned[f"seq{i}"] for i in range(len(seqs))]


# --------------------------------------------------------------------- #
# Alignment -> gap_counts conversion                                    #
# --------------------------------------------------------------------- #
def alignment_to_gap_counts(
    original: str,
    aligned: str,
    length: int,
    max_gaps: int = MAX_GAPS,
) -> tuple[np.ndarray, int]:
    """
    Convert a MUSCLE-aligned sequence to the gap_counts representation.

    The representation is: `gap_counts[i]` = number of gaps to insert
    BEFORE the i-th nucleotide of the original sequence. Trailing gaps
    (after the last nucleotide) are dropped because they cannot be
    represented in a fixed-length (R, L) tensor.

    Args:
        original: the original DNA string (no gaps).
        aligned: the MUSCLE-aligned version (with '-' for gaps).
        length: target length of the gap_counts vector (= L in the
            dataset). Assumed >= len(original).
        max_gaps: values exceeding this are clipped (with count returned).

    Returns:
        (gap_counts, n_clipped) where:
        - gap_counts: np.ndarray of shape (length,) with int8 values
          in [0, max_gaps].
        - n_clipped: number of positions that were clipped to max_gaps.
    """
    out = np.zeros(length, dtype=np.int8)
    n_clipped = 0

    orig_idx = 0
    gap_run = 0
    for ch in aligned:
        if ch == "-":
            gap_run += 1
        else:
            # Commit the accumulated gaps to position orig_idx.
            if orig_idx < length:
                clipped_value = min(gap_run, max_gaps)
                if gap_run > max_gaps:
                    n_clipped += 1
                out[orig_idx] = clipped_value
            gap_run = 0
            orig_idx += 1
    # Trailing gap_run is dropped intentionally: there is no position
    # after the last nucleotide in our fixed-length representation.

    if orig_idx != len(original):
        raise ValueError(
            f"Length mismatch: aligned resolved {orig_idx} nucleotides "
            f"but original has {len(original)}"
        )

    return out, n_clipped


# --------------------------------------------------------------------- #
# CLI                                                                   #
# --------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build supervised warm-start dataset via MUSCLE."
    )
    p.add_argument("--muscle-path", type=str, required=True,
                   help="Full path to muscle(.exe) binary.")
    p.add_argument("--dataset-path", type=str, required=True,
                   help="Input HDF5 with /alignments dataset.")
    p.add_argument("--output-path", type=str, required=True,
                   help="Output HDF5 path for the warm-start dataset.")
    p.add_argument("--max-boards", type=int, default=None,
                   help="Limit processing to the first N boards (debug).")
    p.add_argument("--n-rows", type=int, default=None,
                   help="Expected number of rows per board (auto from HDF5).")
    p.add_argument("--window-len", type=int, default=None,
                   help="Expected sequence length (auto from HDF5).")
    p.add_argument("--keep-zero-gap", action="store_true",
                   help="Tieni anche le board in cui MUSCLE non inserisce gap.")
    return p.parse_args()


def main():
    args = parse_args()

    if not Path(args.muscle_path).exists() and args.muscle_path not in {
        "muscle", "muscle.exe"
    }:
        print(f"ERROR: muscle binary not found at {args.muscle_path}",
              file=sys.stderr)
        sys.exit(1)

    # Load the source dataset.
    with h5py.File(args.dataset_path, "r") as hf:
        boards = hf["alignments"][...]
    n_total = boards.shape[0]
    _, R, L = boards.shape
    if args.n_rows is not None:
        assert R == args.n_rows, f"R mismatch: {R} vs {args.n_rows}"
    if args.window_len is not None:
        assert L == args.window_len, f"L mismatch: {L} vs {args.window_len}"

    n_to_process = args.max_boards or n_total
    print(f"Loaded {n_total} boards (shape {R}x{L}) from {args.dataset_path}")
    print(f"Processing first {n_to_process} with MUSCLE {args.muscle_path}")
    print(f"Output: {args.output_path}")

    kept_states: list[np.ndarray] = []
    kept_targets: list[np.ndarray] = []

    n_zero_gap = 0
    n_with_gap = 0
    n_failed = 0
    n_clip_boards = 0
    total_clip_positions = 0

    for i in tqdm(range(n_to_process), desc="Running MUSCLE", unit="board"):
        board = boards[i]
        seqs = decode_board(board)

        try:
            aligned = run_muscle(seqs, args.muscle_path)
        except Exception as e:
            tqdm.write(f"Board {i}: MUSCLE failed: {e}")
            n_failed += 1
            continue

        # Skip boards where MUSCLE did nothing: zero gaps means no
        # supervised signal to learn from.
        if not any("-" in s for s in aligned):
            n_zero_gap += 1
            if not args.keep_zero_gap:
                continue

        # Convert alignments to gap_counts targets.
        target = np.zeros((R, L), dtype=np.int8)
        board_had_clip = False
        try:
            for r in range(R):
                gc, n_clip = alignment_to_gap_counts(
                    seqs[r], aligned[r], length=L, max_gaps=MAX_GAPS,
                )
                target[r] = gc
                if n_clip > 0:
                    board_had_clip = True
                    total_clip_positions += n_clip
        except ValueError as e:
            tqdm.write(f"Board {i}: conversion failed: {e}")
            n_failed += 1
            continue

        if board_had_clip:
            n_clip_boards += 1

        kept_states.append(board.astype(np.uint8))
        kept_targets.append(target.astype(np.uint8))
        n_with_gap += 1

    n_kept = len(kept_states)
    print("\n=== Warm-start build summary ===")
    print(f"Total boards processed: {n_to_process}")
    print(f"  Failed (MUSCLE or conversion): {n_failed}")
    print(f"  Zero-gap (skipped):            {n_zero_gap}")
    print(f"  Kept (non-trivial):            {n_kept}")
    if n_with_gap > 0:
        print(f"  Boards with clipping:          {n_clip_boards} "
              f"({100 * n_clip_boards / n_with_gap:.1f}% of kept)")
        print(f"  Total clipped positions:       {total_clip_positions}")

    if n_kept == 0:
        print("WARNING: no boards kept. Nothing to write.")
        sys.exit(2)

    # Write HDF5.
    states_arr = np.stack(kept_states)
    targets_arr = np.stack(kept_targets)
    assert states_arr.shape == targets_arr.shape == (n_kept, R, L)

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output_path, "w") as hf:
        hf.create_dataset("states", data=states_arr, compression="gzip")
        hf.create_dataset("targets", data=targets_arr, compression="gzip")
        hf.attrs["muscle_path"] = args.muscle_path
        hf.attrs["n_original"] = int(n_to_process)
        hf.attrs["n_kept"] = int(n_kept)
        hf.attrs["n_clip_boards"] = int(n_clip_boards)
        hf.attrs["total_clip_positions"] = int(total_clip_positions)
        hf.attrs["max_gaps"] = int(MAX_GAPS)
        hf.attrs["source_dataset"] = args.dataset_path

    print(f"\nDone. {n_kept} boards written to {args.output_path}")


if __name__ == "__main__":
    main()