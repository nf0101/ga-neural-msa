"""SSW standalone su board (R, L) arbitrarie via interpolazione delle position embeddings."""
import argparse
import csv
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn.functional as F

import config
from nf_grpo.agent.backbone.msa_transformer import MSATransformerBackbone
from nf_grpo.ssw.aggregator import MSAPairwiseAggregator
from nf_grpo.ssw.soft_sw import hard_nw_align
from dataset_module import FastaDataset, SequenceEncoder
from utils import calculate_metrics
from DPAMSA.env import Environment

GAP_TOKEN = getattr(config, "GAP_TOKEN", 5)
PAD_TOKEN = getattr(config, "PADDING_TOKEN", 0)


def interp_pos_emb(old_weight: torch.Tensor, new_len: int) -> torch.Tensor:
    """Interpola linearmente position embeddings da old_len a new_len."""
    old_len, d = old_weight.shape
    if old_len == new_len:
        return old_weight.clone()
    # (1, d, old_len) -> interp -> (1, d, new_len) -> (new_len, d)
    x = old_weight.t().unsqueeze(0)
    x = F.interpolate(x, size=new_len, mode="linear", align_corners=True)
    return x.squeeze(0).t().contiguous()


def build_scaled_backbone(ckpt_path: str, R_target: int, L_target: int,
                          device: str) -> MSATransformerBackbone:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb_sd = ckpt["backbone_state_dict"]
    d_model = bb_sd["token_embedding.weight"].shape[1]
    vocab = bb_sd["token_embedding.weight"].shape[0] - 1

    # Estendi i position embeddings nel state_dict prima del load.
    bb_sd["row_position_embedding.weight"] = interp_pos_emb(
        bb_sd["row_position_embedding.weight"], R_target)
    bb_sd["col_position_embedding.weight"] = interp_pos_emb(
        bb_sd["col_position_embedding.weight"], L_target)

    backbone = MSATransformerBackbone(
        vocab_size=vocab + 1, num_rows=R_target, max_len=L_target,
        d_model=d_model, n_layers=3, n_heads=4, d_ff=512, dropout=0.0,
        padding_idx=PAD_TOKEN,
    )
    backbone.load_state_dict(bb_sd)
    backbone.to(device).eval()

    aggregator = MSAPairwiseAggregator(
        d_in=d_model, d_proj=None, gap_open=4.0, gap_extend=1.0,
    )
    aggregator.load_state_dict(ckpt["aggregator_state_dict"])
    aggregator.to(device).eval()

    return backbone, aggregator


def strip_pad_gap(row, tokens={PAD_TOKEN, GAP_TOKEN}):
    return [int(t) for t in row if int(t) not in tokens]


def pad_to(row, L):
    return list(row) + [PAD_TOKEN] * (L - len(row))


def nw_traceback(sim_np, gap_open=4.0, gap_extend=1.0):
    """Hard global NW. Returns list of ops: 'M'=match, 'I'=gap in y (consume x), 'D'=gap in x (consume y)."""
    import numpy as np
    Lx, Ly = sim_np.shape
    NEG = -1e9
    M = np.full((Lx+1, Ly+1), NEG)
    X = np.full((Lx+1, Ly+1), NEG)  # gap in y
    Y = np.full((Lx+1, Ly+1), NEG)  # gap in x
    M[0,0] = 0.0
    for i in range(1, Lx+1):
        X[i,0] = -gap_open - (i-1)*gap_extend
    for j in range(1, Ly+1):
        Y[0,j] = -gap_open - (j-1)*gap_extend

    for i in range(1, Lx+1):
        for j in range(1, Ly+1):
            M[i,j] = sim_np[i-1,j-1] + max(M[i-1,j-1], X[i-1,j-1], Y[i-1,j-1])
            X[i,j] = max(M[i-1,j] - gap_open, X[i-1,j] - gap_extend)
            Y[i,j] = max(M[i,j-1] - gap_open, Y[i,j-1] - gap_extend)

    # Traceback from (Lx, Ly).
    ops = []
    i, j = Lx, Ly
    # Scegli matrice di partenza in base al max.
    state = max(["M","X","Y"], key=lambda s: {"M":M,"X":X,"Y":Y}[s][i,j])
    while i > 0 or j > 0:
        if state == "M" and i > 0 and j > 0:
            ops.append("M")
            prev_M = M[i-1,j-1]; prev_X = X[i-1,j-1]; prev_Y = Y[i-1,j-1]
            best = max(prev_M, prev_X, prev_Y)
            state = "M" if best == prev_M else ("X" if best == prev_X else "Y")
            i -= 1; j -= 1
        elif state == "X" and i > 0:
            ops.append("I")  # gap in row y, consume x (row 0)
            best = max(M[i-1,j] - gap_open, X[i-1,j] - gap_extend)
            state = "M" if best == M[i-1,j] - gap_open else "X"
            i -= 1
        elif state == "Y" and j > 0:
            ops.append("D")  # gap in row x (row 0), consume y (row j)
            best = max(M[i,j-1] - gap_open, Y[i,j-1] - gap_extend)
            state = "M" if best == M[i,j-1] - gap_open else "Y"
            j -= 1
        elif i > 0:
            ops.append("I"); i -= 1
        else:
            ops.append("D"); j -= 1
    ops.reverse()
    return ops


def star_align(raw_rows, backbone, aggregator, device):
    R = len(raw_rows)
    L_max = max(len(r) for r in raw_rows)
    padded = [r + [PAD_TOKEN]*(L_max-len(r)) for r in raw_rows]
    state = torch.tensor(padded, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        emb = backbone(state)  # (1, R, L_max, d)

    aligned = [list(raw_rows[0])]

    for j in range(1, R):
        Lx = len(aligned[0])  # current row0 length (con gap già inseriti)
        Ly = len(raw_rows[j])
        with torch.no_grad():
            # Per row 0 ricalcolo embedding solo della parte non-gap, mappata sui suoi indici originali.
            # Più semplice: usa l'embedding originale di row 0, e quello di row j.
            emb0 = emb[:, 0, :len(raw_rows[0])]  # solo posizioni originali
            embj = emb[:, j, :Ly]
            sim = aggregator.similarity(emb0, embj)  # (1, Lx_orig, Ly)
        sim_np = sim[0].cpu().numpy()

        ops = nw_traceback(sim_np, aggregator.gap_open, aggregator.gap_extend)

        # Costruisci nuove righe per row 0 (originale, no gap) e row j.
        new_row0_orig = []
        new_rowj = []
        ix = iy = 0
        seq0_orig = raw_rows[0]
        seqj = raw_rows[j]
        for op in ops:
            if op == "M":
                new_row0_orig.append(seq0_orig[ix]); new_rowj.append(seqj[iy])
                ix += 1; iy += 1
            elif op == "I":  # gap in row j
                new_row0_orig.append(seq0_orig[ix]); new_rowj.append(GAP_TOKEN)
                ix += 1
            elif op == "D":  # gap in row 0 e in tutte le precedenti
                new_row0_orig.append(GAP_TOKEN); new_rowj.append(seqj[iy])
                iy += 1

        # Sostituisco row 0 e adatto tutte le aligned precedenti propagando le D.
        # Per ogni aligned[k] (k<j), riallineo seguendo le posizioni originali di row 0.
        # In aligned[k], le posizioni "originali di row 0" sono quelle dove aligned[0][p] != GAP.
        # Mappa: pos_in_aligned[k] -> pos_originale_in_row0 (cumulativo).
        old_aligned0 = aligned[0]
        new_aligned = []
        for k_row in aligned:
            new_k = []
            orig_pos = 0   # indice in seq0_orig
            for op in ops:
                if op == "M" or op == "I":
                    # Trova il primo pos in old_aligned0[orig_pos:] con valore non-GAP che corrisponde a seq0_orig[ix attuale]
                    # In realtà: ogni "M" o "I" consuma una posizione originale di row 0.
                    # Trova la posizione in old_aligned0 corrispondente.
                    while orig_pos < len(old_aligned0) and old_aligned0[orig_pos] == GAP_TOKEN:
                        new_k.append(k_row[orig_pos])
                        orig_pos += 1
                    if orig_pos < len(old_aligned0):
                        new_k.append(k_row[orig_pos])
                        orig_pos += 1
                    else:
                        new_k.append(GAP_TOKEN)
                elif op == "D":
                    new_k.append(GAP_TOKEN)
            # Propaga eventuali gap finali di aligned originale.
            while orig_pos < len(k_row):
                new_k.append(k_row[orig_pos])
                orig_pos += 1
            new_aligned.append(new_k)

        # Aggiungi row j allineata.
        new_aligned.append(new_rowj)

        # Pad tutte alla stessa lunghezza.
        max_L = max(len(r) for r in new_aligned)
        new_aligned = [r + [GAP_TOKEN]*(max_L - len(r)) for r in new_aligned]
        aligned = new_aligned

    return aligned


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--R", type=int, required=True)
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-report", default=None)
    p.add_argument("--out-csv", default="results/SSW_scalable.csv")
    args = p.parse_args()

    # L_target deve essere un po' più grande di L (per i gap inseribili).
    L_target = args.L + 50
    backbone, aggregator = build_scaled_backbone(
        args.ckpt, R_target=args.R, L_target=L_target, device=args.device,
    )

    encoder = SequenceEncoder(config.NUCLEOTIDE_ENCODING)
    dataset = FastaDataset(args.dataset_dir, encoder=encoder)
    decoder = config.NUCLEOTIDE_DECODING
    report_lines = []
    rows = []
    for item in tqdm(dataset, desc=f"SSW {args.R}x{args.L}"):
        board = item.tensor
        if hasattr(board, "tolist"):
            board = board.tolist()
        raw_rows = [strip_pad_gap(r) for r in board]
        if len(raw_rows) < 2:
            continue
        aligned = star_align(raw_rows, backbone, aggregator, args.device)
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
        print(f"Report: {args.out_report}")
    avg = lambda k: sum(r[k] for r in rows) / len(rows)
    print(f"\n=== SSW scalable {args.R}x{args.L} ({len(rows)} files) ===")
    print(f"  SP={avg(3):+.2f}  CS={avg(5):+.3f}  EM={avg(4):+.2f}  AL={avg(1):+.2f}")


if __name__ == "__main__":
    main()