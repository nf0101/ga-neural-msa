"""
Run GA-DPAMSA inference twice on the same dataset, once using a GRPO
agent as mutation operator and once using an SSW model. Saves separate
report/CSV files and prints a comparison summary at the end.

Usage
-----
    python run_ga_compare.py \
        --dataset-dir datasets/fasta_files/synthetic_dataset_3x30bp \
        --grpo-ckpt weights/grpo_synth/final_NF_GRPO.pt \
        --ssw-ckpt weights/ssw_synth_train/ssw_final.pt \
        --device cuda

Each run produces:
    reports/ga_dpamsa/{dataset_name}_{tag}.txt
    reports/ga_dpamsa/csv/{dataset_name}_{tag}_GA_DPAMSA_results.csv
where tag is 'GRPO_MO' or 'SSW_MO'.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from ga_mutation_unified import patch_ga_mutation


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=str, required=True,
                   help="Folder of FASTA files (one MSA per file).")
    p.add_argument("--grpo-ckpt", type=str, default=None)
    p.add_argument("--ssw-ckpt", type=str, default=None)
    p.add_argument("--mode", type=str, default="mo",
                   choices=["sp", "cs", "mo"])
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def run_one(agent_kind: str, ckpt: str, dataset_dir: str,
            mode: str, device: str, tag: str):
    """Patch GA.mutation and run mainGA.inference."""
    patch_ga_mutation(agent_kind=agent_kind, ckpt_path=ckpt, device=device)

    # Import AFTER patching so the patched method is in effect.
    from dataset_module import FastaDataset, SequenceEncoder
    import config
    import mainGA

    encoder = SequenceEncoder(config.NUCLEOTIDE_ENCODING)
    dataset = FastaDataset(dataset_dir, encoder=encoder)
    print(f"\n=== Running GA-DPAMSA with {agent_kind.upper()} "
          f"on {dataset_dir} ===")
    mainGA.inference(
        mode=mode,
        dataset=dataset,
        model_path=ckpt,            # ignored by our patched mutation
        debug=False,
        truncate_file=True,
    )


def read_csv_summary(csv_path: Path) -> dict:
    """Average SP / CS / EM / AL across rows."""
    with open(csv_path, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    keys = ("Sum of Pairs (SP)", "Column Score (CS)",
            "Exact Matches (EM)", "Alignment Length (AL)")
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r]
        out[k] = sum(vals) / len(vals) if vals else float("nan")
    return out


def main():
    import config
    args = parse_args()

    if not args.grpo_ckpt and not args.ssw_ckpt:
        print("Provide at least one of --grpo-ckpt or --ssw-ckpt.")
        return

    # mainGA writes here by default (legacy DPAMSA paths).
    src_csv_dir = Path(getattr(config, "GA_DPAMSA_INF_CSV_PATH",
                               "results/benchmarks/csv/inference/GA-DPAMSA"))
    src_rep_dir = Path(getattr(config, "GA_DPAMSA_REPORTS_PATH",
                               "results/reports/GA-DPAMSA"))

    # We want to move outputs here.
    out_csv_dir = Path(getattr(config, "GA_NFGRPO_SSW_MSA_CSV_PATH",
                               "results/benchmarks/csv/inference/GA-NFGRPO-SSW"))
    out_rep_dir = Path(getattr(config, "GA_NFGRPO_SSW_MSA_REPORTS_PATH",
                               "results/reports/GA-NFGRPO-SSW"))
    out_csv_dir.mkdir(parents=True, exist_ok=True)
    out_rep_dir.mkdir(parents=True, exist_ok=True)

    ds_name = Path(args.dataset_dir).name
    summaries = {}

    if args.grpo_ckpt:
        run_one("grpo", args.grpo_ckpt, args.dataset_dir,
                args.mode, args.device, tag="GRPO")
        src_csv = src_csv_dir / f"{ds_name}_MO_GA_DPAMSA_results.csv"
        dst_csv = out_csv_dir / f"{ds_name}_MO_GA_NFGRPO_MSA_results.csv"
        if src_csv.exists():
            src_csv.replace(dst_csv)
            summaries["GRPO"] = read_csv_summary(dst_csv)
            print(f"GRPO CSV moved -> {dst_csv}")
        else:
            print(f"WARN: CSV non trovato in {src_csv}")
        src_rep = src_rep_dir / f"{ds_name}_MO.txt"
        dst_rep = out_rep_dir / f"{ds_name}_MO_GA_NFGRPO_MSA.txt"
        if src_rep.exists():
            src_rep.replace(dst_rep)
            print(f"GRPO alignments moved -> {dst_rep}")
        else:
            print(f"WARN: Report non trovato in {src_rep}")

    if args.ssw_ckpt:
        run_one("ssw", args.ssw_ckpt, args.dataset_dir,
                args.mode, args.device, tag="SSW")
        src_csv = src_csv_dir / f"{ds_name}_MO_GA_DPAMSA_results.csv"
        dst_csv = out_csv_dir / f"{ds_name}_MO_GA_NFSSW_MSA_results.csv"
        if src_csv.exists():
            src_csv.replace(dst_csv)
            summaries["SSW"] = read_csv_summary(dst_csv)
            print(f"SSW CSV moved -> {dst_csv}")
        else:
            print(f"WARN: CSV non trovato in {src_csv}")
        src_rep = src_rep_dir / f"{ds_name}_MO.txt"
        dst_rep = out_rep_dir / f"{ds_name}_MO_GA_NFSSW_MSA.txt"
        if src_rep.exists():
            src_rep.replace(dst_rep)
            print(f"SSW alignments moved -> {dst_rep}")
        else:
            print(f"WARN: Report non trovato in {src_rep}")

    # --- Comparison summary. ---
    print("\n" + "=" * 60)
    print("GA-DPAMSA COMPARISON")
    print("=" * 60)
    for agent, s in summaries.items():
        print(f"\n{agent}:")
        for k, v in s.items():
            print(f"  {k:25s}: {v:+.3f}")

    if "GRPO" in summaries and "SSW" in summaries:
        print("\nDelta (SSW - GRPO):")
        for k in summaries["GRPO"]:
            d = summaries["SSW"].get(k, 0) - summaries["GRPO"].get(k, 0)
            print(f"  {k:25s}: {d:+.3f}")


if __name__ == "__main__":
    main()