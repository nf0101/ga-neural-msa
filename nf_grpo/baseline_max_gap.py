"""
Max-gap baseline: what reward does "insert max_gaps gaps everywhere"
produce? This complements baseline_zero_gap.py. Together they bracket
the space of trivial constant policies.

Usage:

    python -m nf_grpo.baseline_max_gap --n-samples 200
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

import config as project_config

from ppo_grpo.data.integer import IntegerStatePreprocessor

from nf_grpo.utils.environment import NFGRPOEnvironment


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", type=str, default=None)
    p.add_argument("--n-samples", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-gaps", type=int,
                   default=getattr(project_config, "MAX_GAPS_PER_POS", 5),
                   help="Fill value. Defaults to config.MAX_GAPS_PER_POS.")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()

    dataset_path = args.dataset_path or os.path.join(
        getattr(project_config, "FASTA_FILES_PATH", "./datasets/fasta_files"),
        "orthodb_v12/hdf5_3x30.h5",
    )
    if not os.path.exists(dataset_path):
        print(f"ERROR: dataset not found at {dataset_path}", file=sys.stderr)
        sys.exit(1)

    try:
        from dataset_module import MSADataset
    except ImportError:
        print("ERROR: dataset_module.MSADataset not importable.",
              file=sys.stderr)
        sys.exit(1)

    dataset = MSADataset(dataset_path)
    print(f"Dataset loaded: {len(dataset)} sub-boards from {dataset_path}")

    def identity_collate(batch):
        return batch

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, collate_fn=identity_collate,
    )

    preprocessor = IntegerStatePreprocessor(project_config, device=args.device)
    env = NFGRPOEnvironment(project_config, device=args.device)

    all_rewards = []
    seen = 0
    for batch in loader:
        state = preprocessor(batch, sanitize=True)
        actions = torch.full_like(state, args.max_gaps)
        rewards, _ = env.evaluate_batch(state, actions)
        all_rewards.append(rewards.detach().cpu())
        seen += state.shape[0]
        if seen >= args.n_samples:
            break

    all_rewards = torch.cat(all_rewards)[:args.n_samples]

    print(f"\n=== Max-gap ({args.max_gaps}) baseline ===")
    print(f"Sub-boards evaluated: {len(all_rewards)}")
    print(f"Mean SP reward: {all_rewards.mean().item():+.2f}")
    print(f"Median SP reward: {all_rewards.median().item():+.2f}")
    print(f"Min SP reward: {all_rewards.min().item():+.2f}")
    print(f"Max SP reward: {all_rewards.max().item():+.2f}")
    print(f"Std: {all_rewards.std().item():.2f}")


if __name__ == "__main__":
    main()