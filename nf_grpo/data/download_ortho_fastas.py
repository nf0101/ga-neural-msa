"""
Download OrthoDB FASTAs for a configurable clade.

Parametric equivalent of the colleague's `ortho_data.py`. The original
script had `CLADE = "Mammalia"` hardcoded and a single `raw/` output
directory. This version parameterizes both via CLI, so Mammalia data
remains untouched while new clades can be downloaded side-by-side.

The download is resumable: already-present files are skipped. This
matters for the OrthoDB REST API, which sometimes drops connections
mid-batch and needs to be retried.

Usage
-----

    python -m nf_grpo.data.download_ortho_fastas \\
        --clade Metazoa \\
        --max-og 2000

Downloads into:

    datasets/fasta_files/orthodb_v12/raw_metazoa/
    datasets/fasta_files/orthodb_v12/dumps/       (shared, TSV metadata)
    ogs_metazoa.txt                               (cached OG list)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm


# Stable OrthoDB v12 endpoints. Same as the colleague's script.
BASE_DUMP_URL = "https://data.orthodb.org/v12/download/odb_data_dump"
FASTA_API_URL = "https://data.orthodb.org/v12/fasta"

# TSV dump filenames. These are SHARED across clades (one download
# serves all clades), so they live outside the per-clade directory.
DUMP_FILES = [
    "odb12v2_levels.tab.gz",
    "odb12v2_level2species.tab.gz",
    "odb12v2_OG2genes.tab.gz",
    "odb12v2_genes.tab.gz",
    "odb12v2_OGs.tab.gz",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download OrthoDB v12 FASTAs for a given clade."
    )
    p.add_argument(
        "--clade", type=str, required=True,
        help="OrthoDB clade name (e.g., Mammalia, Metazoa, Eukaryota).",
    )
    p.add_argument(
        "--max-og", type=int, default=2000,
        help="Maximum number of ortholog groups to download.",
    )
    p.add_argument(
        "--dataset-root", type=str,
        default="datasets/fasta_files/orthodb_v12",
        help="Root directory for all OrthoDB artifacts.",
    )
    p.add_argument(
        "--request-timeout", type=int, default=60,
        help="Per-request timeout in seconds.",
    )
    p.add_argument(
        "--sleep-every", type=int, default=50,
        help="Pause 1 second every N downloads to avoid rate-limiting.",
    )
    return p.parse_args()


# --------------------------------------------------------------------- #
# Step 1: bulk dumps (TSV metadata files, shared across clades)         #
# --------------------------------------------------------------------- #
def download_dumps(out_dir: Path) -> None:
    """Download the OrthoDB TSV dumps if not already present."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in DUMP_FILES:
        dst = out_dir / fn
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = f"{BASE_DUMP_URL}/{fn}"
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(dst, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc=fn
            ) as pbar:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))


# --------------------------------------------------------------------- #
# Step 2: resolve the OG list for a given clade                         #
# --------------------------------------------------------------------- #
def get_ogs_for_clade(dumps_dir: Path, clade: str) -> list[str]:
    """
    Read the TSV dumps and extract all OG IDs belonging to `clade`.

    Raises
    ------
    ValueError
        If `clade` is not present in the levels dump.
    """
    levels = pd.read_csv(
        dumps_dir / "odb12v2_levels.tab.gz",
        sep="\t", header=None, compression="gzip",
        names=["level_taxid", "name", "nr_genes", "nr_ogs", "nr_species"],
    )
    match = levels.loc[levels["name"] == clade]
    if match.empty:
        raise ValueError(
            f"Clade {clade!r} not found in OrthoDB levels. "
            f"Available examples: "
            f"{levels['name'].head(20).tolist()}"
        )
    level_id = match["level_taxid"].iloc[0]
    print(f"Clade {clade!r} -> level_taxid {level_id}", flush=True)

    ogs_df = pd.read_csv(
        dumps_dir / "odb12v2_OGs.tab.gz",
        sep="\t", header=None, compression="gzip",
        names=["og_id", "level_taxid", "og_name"],
    )
    ogs = (
        ogs_df.loc[ogs_df["level_taxid"] == level_id, "og_id"]
        .drop_duplicates()
        .tolist()
    )
    print(f"OGs found for {clade}: {len(ogs)}", flush=True)
    return ogs


def load_or_compute_ogs(
    dumps_dir: Path, clade: str, cache_path: Path
) -> list[str]:
    """Use the cached OG list if available, otherwise compute & cache."""
    if cache_path.exists() and cache_path.stat().st_size > 0:
        print(f"Using cached OG list: {cache_path}", flush=True)
        return [
            line.strip()
            for line in cache_path.read_text().splitlines()
            if line.strip()
        ]
    ogs = get_ogs_for_clade(dumps_dir, clade)
    cache_path.write_text("\n".join(ogs))
    print(f"Cached {len(ogs)} OGs to {cache_path}", flush=True)
    return ogs


# --------------------------------------------------------------------- #
# Step 3: download individual CDS FASTAs                                #
# --------------------------------------------------------------------- #
def download_cds_for_og(
    og_id: str, raw_dir: Path, timeout: int
) -> None:
    """Download the CDS FASTA for a single OG."""
    url = f"{FASTA_API_URL}?id={og_id}&seqtype=cds"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    (raw_dir / f"{og_id}.cds.fasta").write_text(r.text, encoding="utf-8")


def download_all_fastas(
    ogs: list[str],
    raw_dir: Path,
    max_og: int,
    timeout: int,
    sleep_every: int,
) -> None:
    """Download up to `max_og` FASTAs, skipping those already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    limit = min(max_og, len(ogs)) if max_og else len(ogs)

    pbar = tqdm(
        enumerate(ogs[:limit], 1),
        total=limit,
        desc="Downloading OGs",
        unit="og",
        file=sys.stdout,
    )
    for i, og in pbar:
        if not og:
            continue
        out = raw_dir / f"{og}.cds.fasta"
        if out.exists() and out.stat().st_size > 0:
            continue
        try:
            download_cds_for_og(og, raw_dir, timeout)
        except Exception as e:
            tqdm.write(f"Failed [{i}] {og}: {e}")

        if sleep_every > 0 and i % sleep_every == 0:
            time.sleep(1)


# --------------------------------------------------------------------- #
# Main                                                                  #
# --------------------------------------------------------------------- #
def main():
    args = parse_args()

    root = Path(args.dataset_root).resolve()
    dumps_dir = root / "dumps"
    raw_dir = root / f"raw_{args.clade.lower()}"
    cache_path = root / f"ogs_{args.clade.lower()}.txt"

    print(f"Dataset root: {root}", flush=True)
    print(f"Raw output dir: {raw_dir}", flush=True)

    # Step 1: TSV dumps (shared across clades).
    download_dumps(dumps_dir)

    # Step 2: OG list for this clade.
    ogs = load_or_compute_ogs(dumps_dir, args.clade, cache_path)

    # Step 3: per-OG FASTA downloads.
    download_all_fastas(
        ogs=ogs,
        raw_dir=raw_dir,
        max_og=args.max_og,
        timeout=args.request_timeout,
        sleep_every=args.sleep_every,
    )

    # Count what we actually have on disk (some downloads may have failed).
    on_disk = list(raw_dir.glob("*.cds.fasta"))
    print(
        f"\nDone. {len(on_disk)} FASTA files on disk in {raw_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()