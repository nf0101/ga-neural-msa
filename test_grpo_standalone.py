"""Run GRPO agent standalone (no GA) on a FASTA test dir, like SSW standalone."""
import argparse
import csv
from pathlib import Path
from tqdm import tqdm

import torch
import config
from nf_grpo.agent.factory import build_grpo_agent
from dataset_module import FastaDataset, SequenceEncoder
from utils import calculate_metrics
from DPAMSA.env import Environment
import numpy as np

GAP_TOKEN = getattr(config, "GAP_TOKEN", 5)
PAD_TOKEN = getattr(config, "PADDING_TOKEN", 0)


def reconstruct(raw_rows, gap_matrix):
    built = []
    for r, raw_seq in enumerate(raw_rows):
        gaps = gap_matrix[r] if r < len(gap_matrix) else [0]*len(raw_seq)
        seq = []
        for i in range(min(len(raw_seq), len(gaps))):
            seq.append(raw_seq[i])
            n = int(gaps[i])
            if n > 0:
                seq.extend([GAP_TOKEN] * n)
        built.append(seq)
    max_len = max(len(s) for s in built)
    for s in built:
        s.extend([GAP_TOKEN] * (max_len - len(s)))
    return built


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-csv", default="results/GRPO_standalone.csv")
    args = p.parse_args()

    agent = build_grpo_agent(config, device=args.device)
    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    actor_sd = ckpt.get("actor_state") or ckpt.get("actor_state_dict") or ckpt
    agent.actor.load_state_dict(actor_sd)
    agent.eval()

    encoder = SequenceEncoder(config.NUCLEOTIDE_ENCODING)
    dataset = FastaDataset(args.dataset_dir, encoder=encoder)

    rows = []
    for item in tqdm(dataset, desc="GRPO standalone"):
        board = item.tensor  # list of list[int]
        name = item.name

        R = config.AGENT_WINDOW_ROW
        L = config.AGENT_WINDOW_COLUMN

        # board → numpy (R, L)
        if isinstance(board, torch.Tensor):
            board_np = board.cpu().numpy()
        else:
            board_np = np.asarray(board)

        # Pad/crop to (R, L).
        padded = np.full((R, L), PAD_TOKEN, dtype=np.int64)
        for r in range(min(R, board_np.shape[0])):
            row = board_np[r][:L]
            padded[r, :len(row)] = row

        state = torch.from_numpy(padded[None, ...]).to(args.device)

        with torch.no_grad():
            action = agent.get_action(state.cpu().numpy(), deterministic=True)
        gap_matrix = action[0].tolist()

        # raw_rows: strip PAD only (no GAP yet, board is raw).
        raw_rows = []
        for r in range(min(R, board_np.shape[0])):
            row = [int(t) for t in board_np[r] if int(t) != PAD_TOKEN]
            raw_rows.append(row)

        aligned = reconstruct(raw_rows, gap_matrix[:len(raw_rows)])

        env = Environment(aligned, convert_data=False)
        env.set_alignment(aligned)
        m = calculate_metrics(env)
        rows.append([name, m["AL"], m["QTY"], m["SP"], m["EM"], m["CS"]])

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["File", "AL", "QTY", "SP", "EM", "CS"])
        w.writerows(rows)

    avg_sp = sum(r[3] for r in rows) / len(rows)
    avg_cs = sum(r[5] for r in rows) / len(rows)
    avg_em = sum(r[4] for r in rows) / len(rows)
    avg_al = sum(r[1] for r in rows) / len(rows)
    print(f"\n=== GRPO standalone ({len(rows)} files) ===")
    print(f"  SP={avg_sp:+.2f}  CS={avg_cs:+.3f}  EM={avg_em:+.2f}  AL={avg_al:+.2f}")
    print(f"CSV: {args.out_csv}")


if __name__ == "__main__":
    main()