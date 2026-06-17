"""
Prepare OrthoDB FASTAs for a configurable clade.

Parametric equivalent of the colleague's `ortho_preparation.py`. Runs
the 5-step cleaning pipeline: scan symbols, resolve ambiguities,
report duplicates, remove duplicates, cut sequences.

All output directories include the clade name as a suffix, so
Mammalia and Metazoa artifacts live side-by-side without collision.

Usage
-----

    python -m nf_grpo.data.prepare_ortho_fastas --clade Metazoa

Reads from:
    datasets/fasta_files/orthodb_v12/raw_metazoa/

Writes to (in order):
    datasets/fasta_files/orthodb_v12/no_ambig_imp_metazoa/
    datasets/fasta_files/orthodb_v12/unique_no_ambig_imp_metazoa/
    datasets/fasta_files/orthodb_v12/unique_no_ambig_imp_cut_metazoa/

Each step is SKIPPED if the output directory already contains files, so
the script is resumable and re-running it is cheap.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tqdm import tqdm

# Reuse the colleague's utilities: guarantees identical preprocessing
# to the GA-DPAMSA paper.
from dataset_module.data_utils import (
    iter_fasta_files,
    read_fasta,
    write_fasta,
    resolve_ambiguous_sequence,
    find_duplicate_sequences,
    make_unique_records,
    random_cut_length,
    WRAP_DEFAULT,
)


# Fasta patterns accepted by the pipeline.
PATTERNS = ("*.fasta", "*.fa", "*.faa", "*.fna", "*.cds.fasta")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare OrthoDB FASTAs for a given clade."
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
        "--cut-k", type=int, default=300,
        help="Cut threshold K (see random_cut_length).",
    )
    p.add_argument(
        "--cut-h", type=int, default=100,
        help="Cut interval H (see random_cut_length).",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Re-run all steps even if outputs already exist.",
    )
    return p.parse_args()


# --------------------------------------------------------------------- #
# Step 1: scan symbols                                                  #
# --------------------------------------------------------------------- #
def scan_symbols(fasta_dir: Path) -> Counter:
    """Return a Counter of all uppercase symbols in the directory."""
    symbols: Counter[str] = Counter()
    for fasta_path in iter_fasta_files(fasta_dir, patterns=PATTERNS):
        records = read_fasta(fasta_path)
        for _, seq in records:
            symbols.update(seq.upper())
    symbols.pop("", None)

    print("Unique symbols:", " ".join(sorted(symbols.keys())))
    print("Count per symbol:")
    for sym, count in symbols.most_common():
        print(f"  {sym!r}: {count}")
    return symbols


# --------------------------------------------------------------------- #
# Step 2: resolve ambiguous bases                                       #
# --------------------------------------------------------------------- #
def resolve_ambiguities(
    input_dir: Path,
    output_dir: Path,
    symbols: Counter,
    probs_out: Path,
) -> None:
    """Replace ambiguous bases with a probability-matched A/C/G/T draw."""
    output_dir.mkdir(parents=True, exist_ok=True)

    base_counts = {b: symbols.get(b, 0) for b in "ACGT"}
    total = sum(base_counts.values())
    if total == 0:
        raise RuntimeError(
            f"No A/C/G/T bases found in {input_dir}. "
            f"Have the raw FASTAs been downloaded?"
        )
    base_probs = {b: base_counts[b] / total for b in "ACGT"}

    probs_out.write_text(json.dumps(base_probs, indent=2))
    print(f"Base counts: {base_counts}")
    print(f"Total: {total}")
    print(f"Base probabilities: {base_probs}")

    for in_path in tqdm(
        list(iter_fasta_files(
            input_dir, patterns=("*.fasta", "*.fa", "*.fna")
        )),
        desc="Resolving ambiguities",
        unit="file",
    ):
        records = read_fasta(in_path)
        new_records = [
            (h, resolve_ambiguous_sequence(s, base_probs))
            for h, s in records
        ]
        write_fasta(output_dir / in_path.name, new_records, width=60)


# --------------------------------------------------------------------- #
# Step 3: report duplicates                                             #
# --------------------------------------------------------------------- #
def report_duplicates(input_dir: Path) -> None:
    for path in iter_fasta_files(input_dir, patterns=PATTERNS):
        records = read_fasta(path)
        duplicates = find_duplicate_sequences(records)
        print(f"\n=== {path.name} ===")
        if duplicates:
            print(f"Found {len(duplicates)} duplicated sequences:")
            for _, count in duplicates.items():
                print(f" - occurrences: {count}")
        else:
            print("No duplicated sequences found.")


# --------------------------------------------------------------------- #
# Step 4: remove duplicates                                             #
# --------------------------------------------------------------------- #
def remove_duplicates(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for in_path in iter_fasta_files(input_dir, patterns=PATTERNS):
        records = read_fasta(in_path)
        out_records = make_unique_records(records)
        write_fasta(output_dir / in_path.name, out_records)
        print(
            f"{in_path.name}: {len(records)} -> "
            f"{len(out_records)} unique sequences"
        )


# --------------------------------------------------------------------- #
# Step 5: cut sequences                                                 #
# --------------------------------------------------------------------- #
def cut_sequences(
    input_dir: Path, output_dir: Path, K: int, H: int
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for fin in iter_fasta_files(input_dir, patterns=PATTERNS):
        records = read_fasta(fin)
        if not records:
            continue
        new_records = []
        lens_before: list[int] = []
        lens_after: list[int] = []
        for h, s in records:
            new_len = random_cut_length(len(s), K=K, H=H)
            new_records.append((h, s[:new_len]))
            lens_before.append(len(s))
            lens_after.append(new_len)
        write_fasta(output_dir / fin.name, new_records, width=WRAP_DEFAULT)
        print(
            f"{fin.name} | nseq={len(records)} | "
            f"before=[{min(lens_before)}-{max(lens_before)}] | "
            f"after=[{min(lens_after)}-{max(lens_after)}]"
        )


# --------------------------------------------------------------------- #
# Main                                                                  #
# --------------------------------------------------------------------- #
def _dir_has_files(d: Path, patterns=PATTERNS) -> bool:
    if not d.exists():
        return False
    for pat in patterns:
        if any(d.glob(pat)):
            return True
    return False


def main():
    args = parse_args()
    root = Path(args.dataset_root).resolve()
    suffix = args.clade.lower()

    raw_dir = root / f"raw_{suffix}"
    no_ambig_dir = root / f"no_ambig_imp_{suffix}"
    unique_dir = root / f"unique_no_ambig_imp_{suffix}"
    cut_dir = root / f"unique_no_ambig_imp_cut_{suffix}"
    probs_out = root / f"global_base_probs_{suffix}.json"

    if not _dir_has_files(raw_dir):
        raise FileNotFoundError(
            f"No raw FASTAs in {raw_dir}. "
            f"Run `download_ortho_fastas.py --clade {args.clade}` first."
        )

    # Step 1: scan.
    print("Step 1 - Scanning symbols")
    symbols = scan_symbols(raw_dir)

    # Step 2: resolve ambiguities.
    if _dir_has_files(no_ambig_dir) and not args.force:
        print(f"\nStep 2 - SKIP (already present: {no_ambig_dir})")
    else:
        print("\nStep 2 - Resolving ambiguities")
        resolve_ambiguities(raw_dir, no_ambig_dir, symbols, probs_out)

    # Step 3: duplicate report (cheap, always run for logging).
    print("\nStep 3 - Duplicate report")
    report_duplicates(no_ambig_dir)

    # Step 4: remove duplicates.
    if _dir_has_files(unique_dir) and not args.force:
        print(f"\nStep 4 - SKIP (already present: {unique_dir})")
    else:
        print("\nStep 4 - Removing duplicates")
        remove_duplicates(no_ambig_dir, unique_dir)

    # Step 5: cut sequences.
    if _dir_has_files(cut_dir) and not args.force:
        print(f"\nStep 5 - SKIP (already present: {cut_dir})")
    else:
        print("\nStep 5 - Cutting sequences")
        cut_sequences(unique_dir, cut_dir, K=args.cut_k, H=args.cut_h)

    print(f"\nBasic cleaning completed for {args.clade}.")
    print(f"Cut directory: {cut_dir}")


if __name__ == "__main__":
    main()