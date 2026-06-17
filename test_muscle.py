"""
Diagnostic: run MUSCLE on the first N boards of the dataset and count
how many times it produces a non-trivial alignment (i.e., at least one
gap). If the fraction is too low (say < 30%), MUSCLE cannot serve as a
useful warm-start teacher on this dataset.

Usage:
    python test_muscle_stats.py --muscle-path path/to/muscle.exe
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

import config as project_config

DECODER = project_config.NUCLEOTIDE_DECODING


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset-path", type=str,
        default="datasets/fasta_files/orthodb_v12/hdf5_3x30_metazoa.h5",
    )
    p.add_argument(
        "--muscle-path", type=str, required=True,
        help="Full path to muscle.exe (or 'muscle' if in PATH).",
    )
    p.add_argument("--n-boards", type=int, default=100)
    return p.parse_args()


def decode_board(board_int, decoder):
    """Decode a (R, L) integer matrix to list of DNA strings."""
    seqs = []
    for row in board_int:
        s = "".join(decoder.get(int(x), "N") for x in row)
        s = s.rstrip(decoder.get(0, "P"))  # strip trailing padding
        seqs.append(s)
    return seqs


def run_muscle(seqs, muscle_path):
    """Run MUSCLE on a list of sequences, return aligned sequences."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fa_in = tmp / "in.fasta"
        fa_out = tmp / "out.fasta"

        # Write FASTA
        with open(fa_in, "w") as f:
            for i, s in enumerate(seqs):
                f.write(f">seq{i}\n{s}\n")

        # Try MUSCLE v5 syntax first.
        result = subprocess.run(
            [muscle_path, "-align", str(fa_in),
             "-output", str(fa_out)],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode != 0:
            # Fall back to v3.8 syntax.
            result = subprocess.run(
                [muscle_path, "-in", str(fa_in),
                 "-out", str(fa_out)],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"MUSCLE failed: {result.stderr}"
                )

        # Parse output FASTA
        aligned = {}
        with open(fa_out) as f:
            current_header = None
            current_seq = []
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

        # Return in original order (seq0, seq1, ...).
        return [aligned[f"seq{i}"] for i in range(len(seqs))]


def main():
    args = parse_args()

    # Verify MUSCLE exists
    if not Path(args.muscle_path).exists() and args.muscle_path not in {
        "muscle", "muscle.exe"
    }:
        print(f"ERROR: muscle not found at {args.muscle_path}")
        sys.exit(1)

    # Load dataset
    with h5py.File(args.dataset_path, "r") as hf:
        boards = hf["alignments"][:args.n_boards]
    print(f"Loaded {len(boards)} boards from {args.dataset_path}")

    # Statistics
    n_no_gaps = 0
    n_with_gaps = 0
    n_failed = 0
    gap_counts_dist = Counter()
    total_gaps_list = []

    for i, board in enumerate(boards):
        seqs = decode_board(board, DECODER)
        try:
            aligned = run_muscle(seqs, args.muscle_path)
        except Exception as e:
            print(f"Board {i}: MUSCLE failed: {e}")
            n_failed += 1
            continue

        total_gaps = sum(s.count("-") for s in aligned)
        total_gaps_list.append(total_gaps)
        gap_counts_dist[total_gaps] += 1

        if total_gaps == 0:
            n_no_gaps += 1
        else:
            n_with_gaps += 1

        if (i + 1) % 20 == 0:
            print(
                f"Progress {i+1}/{len(boards)}: "
                f"{n_no_gaps} zero-gap, {n_with_gaps} with-gaps, "
                f"{n_failed} failed"
            )

    print("\n=== MUSCLE warm-start feasibility ===")
    print(f"Total boards processed: {len(boards)}")
    print(f"  Failed:         {n_failed}")
    print(f"  Zero gaps:      {n_no_gaps} ({100 * n_no_gaps / len(boards):.1f}%)")
    print(f"  With gaps:      {n_with_gaps} ({100 * n_with_gaps / len(boards):.1f}%)")
    if total_gaps_list:
        gaps_arr = np.array(total_gaps_list)
        print(f"\nGap-count statistics over all boards:")
        print(f"  Mean total gaps per board: {gaps_arr.mean():.2f}")
        print(f"  Median: {np.median(gaps_arr):.1f}")
        print(f"  Max:    {gaps_arr.max()}")
        print(f"  Distribution (total gaps -> count):")
        for g, c in sorted(gap_counts_dist.items())[:20]:
            print(f"    {g:3d} gaps: {c} boards")

    # Verdict
    print()
    pct_with_gaps = 100 * n_with_gaps / max(1, len(boards))
    if pct_with_gaps < 20:
        print("VERDICT: MUSCLE produces mostly trivial alignments on this")
        print("         dataset. Warm-start via MUSCLE will NOT help.")
    elif pct_with_gaps < 50:
        print("VERDICT: MUSCLE produces non-trivial alignments on a")
        print("         significant minority of boards. Warm-start may")
        print("         partially help.")
    else:
        print("VERDICT: MUSCLE produces non-trivial alignments on most")
        print("         boards. Warm-start is feasible.")


if __name__ == "__main__":
    main()