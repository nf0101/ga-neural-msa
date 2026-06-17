"""Run MSAProbs on a metazoa test FASTA dir and compute SP/CS/EM/AL."""
import argparse
import csv
import os
import subprocess
from pathlib import Path
from tqdm import tqdm

import config
from DPAMSA.env import Environment
from utils import calculate_metrics
from dataset_module import FastaDataset, SequenceEncoder

MSAPROBS_EXE = r"MsaProbs\MSAProbs-0.9.7\MSAProbs\msaprobs.exe"


def run_msaprobs(in_fasta: Path, out_fasta: Path) -> bool:
    try:
        subprocess.run(
            [MSAPROBS_EXE, str(in_fasta), "-o", str(out_fasta)],
            check=True, capture_output=True, timeout=120,
        )
        return out_fasta.exists()
    except Exception as e:
        print(f"  FAILED on {in_fasta.name}: {e}")
        return False


def parse_aligned_fasta(path: Path) -> list[list[int]]:
    enc = config.NUCLEOTIDE_ENCODING
    seqs, cur = [], []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if cur: seqs.append(cur); cur = []
        else:
            cur.extend(enc.get(c, 0) for c in line.strip())
    if cur: seqs.append(cur)
    return seqs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", required=True,
                   help="Directory with input FASTA files (one MSA each).")
    p.add_argument("--out-dir", default="reports/MSAProbs")
    args = p.parse_args()

    in_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    aligned_dir = out_dir / "aligned"
    aligned_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    files = sorted(in_dir.glob("*.fasta")) + sorted(in_dir.glob("*.fa"))
    for fasta in tqdm(files, desc="MSAProbs"):
        out_fa = aligned_dir / fasta.name
        if not run_msaprobs(fasta, out_fa):
            continue
        alignment = parse_aligned_fasta(out_fa)
        env = Environment(alignment, convert_data=False)
        env.set_alignment(alignment)
        m = calculate_metrics(env)
        rows.append([fasta.name, m["AL"], m["QTY"], m["SP"], m["EM"], m["CS"]])

    csv_path = out_dir / f"{in_dir.name}_MSAProbs_results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["File Name", "Alignment Length (AL)",
                    "Number of Sequences (QTY)", "Sum of Pairs (SP)",
                    "Exact Matches (EM)", "Column Score (CS)"])
        w.writerows(rows)

    if rows:
        avg_sp = sum(r[3] for r in rows) / len(rows)
        avg_cs = sum(r[5] for r in rows) / len(rows)
        avg_em = sum(r[4] for r in rows) / len(rows)
        avg_al = sum(r[1] for r in rows) / len(rows)
        print(f"\n=== MSAProbs on {in_dir.name} ({len(rows)} files) ===")
        print(f"  SP={avg_sp:+.2f}  CS={avg_cs:+.3f}  EM={avg_em:+.2f}  AL={avg_al:+.2f}")
    print(f"\nCSV: {csv_path}")


if __name__ == "__main__":
    main()