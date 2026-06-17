"""
Merge a folder of FASTA files into a single HDF5 dataset compatible
with `dataset_module.MSADataset`.

Each FASTA file represents one MSA "board" with R sequences. This
script reads all FASTAs in `--input-dir`, encodes the sequences via
`config.NUCLEOTIDE_ENCODING`, truncates/pads to (R, L), and writes
them as `alignments` dataset shape (N, R, L) uint8 -- the same format
produced by `cut_boards.py`.

Usage
-----
    python merge_fasta_to_hdf5.py \
        --input-dir datasets/fasta_files/synthetic_dataset_3x30bp \
        --output datasets/fasta_files/synthetic_3x30.h5 \
        --rows 3 --cols 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

import config


def parse_fasta(path: Path) -> list[str]:
    """Return the list of raw sequence strings in a FASTA file."""
    seqs: list[str] = []
    current: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    seqs.append("".join(current))
                    current = []
            else:
                current.append(line)
    if current:
        seqs.append("".join(current))
    return seqs


def encode_sequence(seq: str, length: int, padding_idx: int,
                    encoding: dict[str, int]) -> np.ndarray:
    """Encode a single sequence to a uint8 array of fixed length."""
    out = np.full(length, padding_idx, dtype=np.uint8)
    for i, ch in enumerate(seq[:length]):
        out[i] = encoding.get(ch, encoding.get(ch.upper(), padding_idx))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=str, required=True,
                   help="Folder containing .fasta files (one board per file).")
    p.add_argument("--output", type=str, required=True,
                   help="Path to the output HDF5 file.")
    p.add_argument("--rows", type=int, default=3,
                   help="Number of sequences per board (R). Default: 3.")
    p.add_argument("--cols", type=int, default=30,
                   help="Sequence length (L). Default: 30.")
    p.add_argument("--pattern", type=str, default="*.fasta",
                   help="Glob pattern for input files. Default: *.fasta")
    p.add_argument("--strict", action="store_true",
                   help="Skip files that do not have exactly --rows sequences.")
    args = p.parse_args()

    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        print(f"ERROR: input dir does not exist: {in_dir}", file=sys.stderr)
        sys.exit(1)

    files = sorted(in_dir.glob(args.pattern))
    if not files:
        print(f"ERROR: no files matching {args.pattern} in {in_dir}",
              file=sys.stderr)
        sys.exit(1)

    padding_idx = getattr(config, "PADDING_TOKEN", 0)
    encoding = config.NUCLEOTIDE_ENCODING
    R, L = args.rows, args.cols

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    boards = []
    skipped = 0
    for fasta in tqdm(files, desc="Reading FASTA"):
        seqs = parse_fasta(fasta)
        if args.strict and len(seqs) != R:
            print(f"  skip {fasta.name}: has {len(seqs)} sequences, "
                  f"expected {R}", file=sys.stderr)
            skipped += 1
            continue
        if len(seqs) < R:
            # Pad missing rows with all-padding.
            seqs = seqs + [""] * (R - len(seqs))
        seqs = seqs[:R]

        board = np.stack([
            encode_sequence(s, L, padding_idx, encoding) for s in seqs
        ], axis=0)                                         # (R, L)
        boards.append(board)

    if not boards:
        print("ERROR: no valid boards collected.", file=sys.stderr)
        sys.exit(1)

    arr = np.stack(boards, axis=0)                          # (N, R, L)

    with h5py.File(out_path, "w") as hf:
        hf.create_dataset("alignments", data=arr, dtype="uint8",
                          chunks=(1, R, L))

    print(f"Done. Wrote {arr.shape[0]} boards to {out_path} "
          f"(shape={arr.shape}, skipped={skipped}).")


if __name__ == "__main__":
    main()