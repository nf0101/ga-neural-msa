"""
Run MUSCLE on every FASTA in a folder and compute SP/CS/EM/AL with
the project's metric calculator.

    python launch_muscle.py \
        --input-dir datasets/fasta_files/orthodb_v12/fasta_3x30_metazoa_test \
        --muscle path/to/muscle.exe \
        --output-csv reports/csv/muscle_3x30_metazoa.csv
"""
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

from tqdm import tqdm
import config
import utils
from dataset_module import FastaDataset, FastaContent, SequenceEncoder


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=str, required=True)
    p.add_argument("--muscle", type=str, required=True,
                   help="Path to muscle executable.")
    p.add_argument("--output-csv", type=str, required=True)
    return p.parse_args()


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    """Return list of (header, sequence)."""
    records = []
    header = None
    seq_lines = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_lines)))
                header = line[1:]
                seq_lines = []
            else:
                seq_lines.append(line)
        if header is not None:
            records.append((header, "".join(seq_lines)))
    return records


def main():
    args = parse_args()
    in_dir = Path(args.input_dir)
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Alignments output dir: same parent as the CSV, named "<csv_stem>_alignments".
    align_dir = out_csv.parent / f"{out_csv.stem}_alignments"
    align_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving alignments to: {align_dir}")

    fastas = sorted(in_dir.glob("*.fasta"))
    rows_out = []

    for fasta_path in tqdm(fastas, desc="MUSCLE"):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".fasta", delete=False
        ) as out_tmp:
            out_path = out_tmp.name

        try:
            # Run MUSCLE.
            subprocess.run(
                [args.muscle, "-align", str(fasta_path), "-output", out_path],
                check=True, capture_output=True,
            )

            # Read aligned output and encode to int rows.
            aligned_records = parse_fasta(Path(out_path))
            enc_map = config.NUCLEOTIDE_ENCODING
            pad = getattr(config, "PADDING_TOKEN", 0)
            seqs_int = [
                [enc_map.get(c.upper(), pad) for c in seq]
                for _, seq in aligned_records
            ]

            # Save the aligned FASTA permanently.
            persistent_path = align_dir / fasta_path.name
            with open(persistent_path, "w") as f:
                for header, seq in aligned_records:
                    f.write(f">{header}\n{seq}\n")

            # Compute metrics via project utility (legacy DPAMSA env).
            from DPAMSA.env import Environment
            env = Environment(seqs_int, convert_data=False)
            Environment.set_alignment(env, seqs_int)
            metrics = utils.calculate_metrics(env)

            rows_out.append({
                "File Name": fasta_path.name,
                "Number of Sequences (QTY)": metrics["QTY"],
                "Alignment Length (AL)": metrics["AL"],
                "Sum of Pairs (SP)": metrics["SP"],
                "Exact Matches (EM)": metrics["EM"],
                "Column Score (CS)": metrics["CS"],
            })
        except subprocess.CalledProcessError as e:
            print(f"MUSCLE failed on {fasta_path.name}: {e.stderr.decode()[:200]}")
        finally:
            Path(out_path).unlink(missing_ok=True)

    # Write CSV.
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    # Summary.
    keys = ("Sum of Pairs (SP)", "Column Score (CS)",
            "Exact Matches (EM)", "Alignment Length (AL)")
    print("\nMUSCLE summary:")
    for k in keys:
        vals = [r[k] for r in rows_out]
        print(f"  {k:25s}: {sum(vals)/len(vals):+.3f}")


if __name__ == "__main__":
    main()