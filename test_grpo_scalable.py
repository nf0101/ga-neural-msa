"""GRPO standalone su board (R, L) arbitrarie."""
import argparse
import csv
from pathlib import Path
from tqdm import tqdm

import numpy as np
import torch
import torch.nn.functional as F

import config
from nf_grpo.agent.factory import build_grpo_agent
from dataset_module import FastaDataset, SequenceEncoder
from utils import calculate_metrics
from DPAMSA.env import Environment

GAP_TOKEN = getattr(config, "GAP_TOKEN", 5)
PAD_TOKEN = getattr(config, "PADDING_TOKEN", 0)


def interp_pos_emb(old_w: torch.Tensor, new_len: int) -> torch.Tensor:
    old_len, d = old_w.shape
    if old_len == new_len:
        return old_w.clone()
    x = old_w.t().unsqueeze(0)  # (1, d, old_len)
    x = F.interpolate(x, size=new_len, mode="linear", align_corners=True)
    return x.squeeze(0).t().contiguous()


def reconstruct(raw_rows, gap_matrix):
    """Insert gap_matrix[r][i] gaps after position i of raw_rows[r]."""
    built = []
    for r, raw_seq in enumerate(raw_rows):
        gaps = gap_matrix[r] if r < len(gap_matrix) else [0] * len(raw_seq)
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
    p.add_argument("--R", type=int, required=True)
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-csv", default="results/GRPO_scalable.csv")
    p.add_argument("--out-report", default=None)
    args = p.parse_args()

    L_buf = args.L + 16  # match factory safety margin
    agent = build_grpo_agent(
        config, device=args.device,
        num_rows=args.R, max_len=args.L,
    )

    # Load checkpoint + interp pos embeddings.
    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    actor_sd = ckpt.get("actor_state") or ckpt.get("actor_state_dict") or ckpt
    new_sd = dict(actor_sd)
    row_key = "backbone.row_position_embedding.weight"
    col_key = "backbone.col_position_embedding.weight"
    if row_key in actor_sd:
        new_sd[row_key] = interp_pos_emb(actor_sd[row_key], args.R)
    if col_key in actor_sd:
        new_sd[col_key] = interp_pos_emb(actor_sd[col_key], L_buf)
    missing, unexp = agent.actor.load_state_dict(new_sd, strict=False)
    print(f"Load: missing={len(missing)} unexpected={len(unexp)}")
    agent.eval()

    encoder = SequenceEncoder(config.NUCLEOTIDE_ENCODING)
    dataset = FastaDataset(args.dataset_dir, encoder=encoder)
    decoder = config.NUCLEOTIDE_DECODING

    rows = []
    report_lines = []
    for item in tqdm(dataset, desc=f"GRPO {args.R}x{args.L}"):
        board = item.tensor
        if isinstance(board, torch.Tensor):
            board_np = board.cpu().numpy()
        else:
            board_np = np.asarray(board)

        padded = np.full((args.R, args.L), PAD_TOKEN, dtype=np.int64)
        for r in range(min(args.R, board_np.shape[0])):
            row = board_np[r][:args.L]
            padded[r, :len(row)] = row

        state = torch.from_numpy(padded[None, ...]).to(args.device)
        with torch.no_grad():
            action = agent.get_action(state.cpu().numpy(), deterministic=True)
        gap_matrix = action[0].tolist()

        raw_rows = []
        for r in range(min(args.R, board_np.shape[0])):
            row_clean = [int(t) for t in board_np[r] if int(t) != PAD_TOKEN]
            raw_rows.append(row_clean)

        aligned = reconstruct(raw_rows, gap_matrix[:len(raw_rows)])
        from utils import clean_unnecessary_gaps
        clean_unnecessary_gaps(aligned)
        env = Environment(aligned, convert_data=False)
        Environment.set_alignment(env, aligned)
        m = calculate_metrics(env)
        rows.append([item.name, m["AL"], m["QTY"], m["SP"], m["EM"], m["CS"]])

        if args.out_report:
            report_lines.append(f"File: {item.name}")
            report_lines.append(f"AL={m['AL']} QTY={m['QTY']} SP={m['SP']} EM={m['EM']} CS={m['CS']:.3f}")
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

    avg = lambda k: sum(r[k] for r in rows) / len(rows)
    print(f"\n=== GRPO scalable {args.R}x{args.L} ({len(rows)} files) ===")
    print(f"  SP={avg(3):+.2f}  CS={avg(5):+.3f}  EM={avg(4):+.2f}  AL={avg(1):+.2f}")


if __name__ == "__main__":
    main()