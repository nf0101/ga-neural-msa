"""Generate FASTA test files of arbitrary (N, W) shape from prepared metazoa FASTAs."""
import argparse
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset_module import FastaWindowDataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clade", default="metazoa")
    p.add_argument("--n-rows", type=int, required=True)
    p.add_argument("--window-len", type=int, required=True)
    p.add_argument("--n-files", type=int, default=100)
    p.add_argument("--dataset-root",
                   default="datasets/fasta_files/orthodb_v12")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    root = Path(args.dataset_root)
    prepared = root / f"unique_no_ambig_imp_cut_{args.clade.lower()}"
    if not prepared.exists():
        raise FileNotFoundError(
            f"{prepared} missing. Run prepare_ortho_fastas.py --clade {args.clade}"
        )

    out = Path(args.out_dir) if args.out_dir else (
        Path("datasets/fasta_files") /
        f"fasta_{args.n_rows}x{args.window_len}_{args.clade.lower()}_test"
    )
    out.mkdir(parents=True, exist_ok=True)

    ds = FastaWindowDataset(
        input_dir=prepared, transform=None,
        max_seqs_per_block=args.n_rows,
        window_len=args.window_len,
        keep_incomplete_windows=False,
        drop_incomplete_groups=True,
        drop_incomplete_windows_by_seqcount=True,
        seed=config.SEED + 12345,   # different seed from training!
    )
    loader = DataLoader(ds, batch_size=None, num_workers=0)

    written = 0
    for item in tqdm(loader, desc=f"{args.n_rows}x{args.window_len}"):
        if written >= args.n_files:
            break
        records = item["records"]
        if len(records) < args.n_rows:
            continue
        fp = out / f"test_{written:03d}.fasta"
        with open(fp, "w") as f:
            for h, s in records[:args.n_rows]:
                f.write(f">{h}\n{s[:args.window_len]}\n")
        written += 1

    print(f"\n{written} test files written to {out}")


if __name__ == "__main__":
    main()