"""
Build an HDF5 training dataset from prepared FASTAs.

Parametric equivalent of the colleague's `cut_boards.py`. Takes the
cleaned FASTA directory produced by `prepare_ortho_fastas.py` and
emits a single HDF5 file containing up to `--max-boards` sub-boards
of shape (N rows, W columns).

The output filename encodes the clade so multiple datasets coexist:

    datasets/fasta_files/orthodb_v12/hdf5_3x30_metazoa.h5

Usage
-----

    python -m nf_grpo.data.build_hdf5_dataset \\
        --clade Metazoa --n-rows 3 --window-len 30

For a full replication of the GA-DPAMSA paper setups:

    # 3x30
    python -m nf_grpo.data.build_hdf5_dataset --clade Metazoa
    # 6x30
    python -m nf_grpo.data.build_hdf5_dataset --clade Metazoa --n-rows 6
    # 6x60
    python -m nf_grpo.data.build_hdf5_dataset --clade Metazoa --n-rows 6 --window-len 60
    # 12x150
    python -m nf_grpo.data.build_hdf5_dataset --clade Metazoa --n-rows 12 --window-len 150
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as project_config

# Reuse the colleague's dataset module.
from dataset_module import FastaWindowDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build an HDF5 training dataset from prepared FASTAs."
    )
    p.add_argument(
        "--clade", type=str, required=True,
        help="OrthoDB clade name used as directory suffix.",
    )
    p.add_argument(
        "--dataset-root", type=str,
        default="datasets/fasta_files/orthodb_v12",
    )
    p.add_argument(
        "--n-rows", type=int, default=3,
        help="Number of sequences per sub-board.",
    )
    p.add_argument(
        "--window-len", type=int, default=30,
        help="Length of each sequence window.",
    )
    p.add_argument(
        "--max-boards", type=int, default=20_000,
        help="Maximum number of sub-boards in the final HDF5.",
    )
    p.add_argument(
        "--seed", type=int,
        default=getattr(project_config, "SEED", 42),
        help="Seed used by FastaWindowDataset for deterministic sampling.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.dataset_root).resolve()
    suffix = args.clade.lower()

    prepared_dir = root / f"unique_no_ambig_imp_cut_{suffix}"
    if not prepared_dir.exists() or not any(prepared_dir.iterdir()):
        raise FileNotFoundError(
            f"Prepared FASTAs not found in {prepared_dir}. "
            f"Run `prepare_ortho_fastas.py --clade {args.clade}` first."
        )

    # Output HDF5 filename encodes the clade AND the board shape.
    hdf5_file = (
        root / f"hdf5_{args.n_rows}x{args.window_len}_{suffix}.h5"
    )
    hdf5_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"Reading FASTAs from: {prepared_dir}")
    print(f"Writing HDF5 to:     {hdf5_file}")
    print(f"Shape per board:     ({args.n_rows}, {args.window_len})")

    # Build the dataset using the colleague's implementation. This is
    # intentional: it guarantees identical windowing semantics to the
    # Mammalia training set, so downstream results are comparable.
    dataset = FastaWindowDataset(
        input_dir=prepared_dir,
        transform=None,
        max_seqs_per_block=args.n_rows,
        window_len=args.window_len,
        keep_incomplete_windows=False,
        drop_incomplete_groups=True,
        drop_incomplete_windows_by_seqcount=True,
        seed=args.seed,
    )

    loader = DataLoader(dataset, batch_size=None, num_workers=0)
    encoding_map = project_config.NUCLEOTIDE_ENCODING

    try:
        total_items = min(len(dataset), args.max_boards)
    except TypeError:
        total_items = args.max_boards

    N, W = args.n_rows, args.window_len
    with h5py.File(hdf5_file, "w") as hf:
        dset = hf.create_dataset(
            "alignments",
            shape=(total_items, N, W),
            dtype="uint8",
            chunks=(1, N, W),
        )

        total_written = 0
        pbar = tqdm(total=total_items, desc="Building HDF5")
        for item in loader:
            if total_written >= args.max_boards:
                break

            records = item["records"]
            matrix = np.zeros((N, W), dtype="uint8")
            for i, (_header, seq_string) in enumerate(records):
                if i >= N:
                    break
                int_seq = [encoding_map.get(ch, 0) for ch in seq_string[:W]]
                if len(int_seq) < W:
                    int_seq.extend([0] * (W - len(int_seq)))
                matrix[i, :] = int_seq

            dset[total_written, :, :] = matrix
            total_written += 1
            pbar.update(1)
        pbar.close()

        if total_written < total_items:
            print(
                f"Fewer sub-boards than expected. "
                f"Resizing HDF5 to {total_written}."
            )
            dset.resize((total_written, N, W))

    print(
        f"\nDone. {total_written} alignments written to {hdf5_file}",
        flush=True,
    )


if __name__ == "__main__":
    main()