"""Run SSW (transformer + hard NW) standalone on a FASTA test dir."""
import argparse
import csv
from pathlib import Path
from tqdm import tqdm

import config
from ga_mutation_unified import _build_ssw_mutator
from dataset_module import FastaDataset, SequenceEncoder
from utils import calculate_metrics
from DPAMSA.env import Environment


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-csv", default="results/SSW_standalone.csv")
    p.add_argument("--out-report", default=None,
                   help="Optional path to save aligned FASTAs report.")
    args = p.parse_args()

    mutator = _build_ssw_mutator(args.ckpt, device=args.device)

    encoder = SequenceEncoder(config.NUCLEOTIDE_ENCODING)
    dataset = FastaDataset(args.dataset_dir, encoder=encoder)

    decoder = config.NUCLEOTIDE_DECODING

    rows = []
    report_lines = []
    for item in tqdm(dataset, desc="SSW standalone"):
        board = item.tensor
        if hasattr(board, "tolist"):
            board = board.tolist()
        else:
            board = [list(r) for r in board]

        aligned = mutator(board)

        env = Environment(aligned, convert_data=False)
        Environment.set_alignment(env, aligned)
        m = calculate_metrics(env)
        rows.append([item.name, m["AL"], m["QTY"], m["SP"], m["EM"], m["CS"]])

        if args.out_report:
            report_lines.append(f"File: {item.name}")
            report_lines.append(f"AL={m['AL']} SP={m['SP']} EM={m['EM']} CS={m['CS']:.3f}")
            report_lines.append("Alignment:")
            for row in aligned:
                seq = "".join(decoder.get(int(t), "?") for t in row)
                report_lines.append(seq)
            report_lines.append("")

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["File", "AL", "QTY", "SP", "EM", "CS"])
        w.writerows(rows)

    if args.out_report:
        Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_report).write_text("\n".join(report_lines), encoding="utf-8")
        print(f"Report: {args.out_report}")

    avg_sp = sum(r[3] for r in rows) / len(rows)
    avg_cs = sum(r[5] for r in rows) / len(rows)
    avg_em = sum(r[4] for r in rows) / len(rows)
    avg_al = sum(r[1] for r in rows) / len(rows)
    print(f"\n=== SSW standalone ({len(rows)} files) ===")
    print(f"  SP={avg_sp:+.2f}  CS={avg_cs:+.3f}  EM={avg_em:+.2f}  AL={avg_al:+.2f}")
    print(f"CSV: {args.out_csv}")

if __name__ == "__main__":
    main()