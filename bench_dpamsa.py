"""Benchmark DPAMSA standalone + GA-DPAMSA su dataset metazoa."""
import argparse
import csv
from pathlib import Path

import config
from dataset_module import FastaDataset, SequenceEncoder
from mainGA import inference as ga_inference
from DPAMSA.main import inference as dpamsa_inference


def avg_metrics(csv_path):
    if not Path(csv_path).exists():
        return None
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    keys = ("Sum of Pairs (SP)", "Column Score (CS)",
            "Exact Matches (EM)", "Alignment Length (AL)")
    return {k: sum(float(r[k]) for r in rows) / len(rows) for k in keys}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--model", default="new_model_3x30")
    p.add_argument("--mode", default="sp", choices=["sp", "cs", "mo"])
    p.add_argument("--skip-dpamsa", action="store_true",
                   help="Skip DPAMSA standalone (use on R/L != 3x30).")
    args = p.parse_args()

    encoder = SequenceEncoder(config.NUCLEOTIDE_ENCODING)
    dataset = FastaDataset(args.dataset_dir, encoder=encoder)
    ds_name = Path(args.dataset_dir).name

    # GA-DPAMSA
    print(f"\n=== GA-DPAMSA on {ds_name} ===")
    ga_inference(mode=args.mode, dataset=dataset,
                 model_path=args.model, debug=False, truncate_file=True)
    mode_tag = {"sp": "Max_SP", "cs": "Max_CS", "mo": "MO"}[args.mode]
    ga_csv = Path(config.GA_DPAMSA_INF_CSV_PATH) / f"{ds_name}_{mode_tag}_GA_DPAMSA_results.csv"
    ga_m = avg_metrics(ga_csv)
    if ga_m:
        print(f"GA-DPAMSA: SP={ga_m['Sum of Pairs (SP)']:+.2f} "
              f"CS={ga_m['Column Score (CS)']:+.3f} "
              f"EM={ga_m['Exact Matches (EM)']:+.2f} "
              f"AL={ga_m['Alignment Length (AL)']:+.2f}")

    # DPAMSA standalone
    if not args.skip_dpamsa:
        print(f"\n=== DPAMSA standalone on {ds_name} ===")
        dpamsa_inference(dataset=dataset, model_path=args.model, truncate_file=True)
        dp_csv = Path(config.DPAMSA_INF_CSV_PATH) / f"{ds_name}_DPAMSA_results.csv"
        dp_m = avg_metrics(dp_csv)
        if dp_m:
            print(f"DPAMSA: SP={dp_m['Sum of Pairs (SP)']:+.2f} "
                  f"CS={dp_m['Column Score (CS)']:+.3f} "
                  f"EM={dp_m['Exact Matches (EM)']:+.2f} "
                  f"AL={dp_m['Alignment Length (AL)']:+.2f}")
    else:
        print("\n=== DPAMSA standalone: SKIPPED (--skip-dpamsa) ===")

if __name__ == "__main__":
    main()