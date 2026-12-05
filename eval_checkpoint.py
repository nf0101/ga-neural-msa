"""
Fase 0 - protocollo di valutazione comune.

Valuta uno o piu' checkpoint sullo STESSO insieme fisso di board, con le
metriche definite come in GA-DPAMSA (utils.get_sum_of_pairs / env.py):

    SP      somma sulle coppie di righe; gap contro qualsiasi cosa
            (anche gap-gap) = GAP_PENALTY, match = MATCH_REWARD,
            mismatch = MISMATCH_PENALTY
    EM      numero di colonne identiche e senza gap
    CS      EM / AL
    AL      lunghezza effettiva dell'allineamento della singola board
    ALLGAP  colonne interne fatte solo di gap (rilevatore di degenerazione)

Ogni board e' valutata sulla SUA larghezza: le colonne finali aggiunte solo
per pareggiare la larghezza del batch vengono rimosse e i token di padding
sono trattati come gap. Il risultato quindi non dipende dalle altre board
del batch ne' dal reward usato in training.

Due sorgenti possibili per le board:

  --dataset-path      HDF5 di allineamenti (chiave "alignments"). Righe extra:
                        reference  l'allineamento originale del dataset
                        noop       nessun gap (tutte azioni 0)
  --warmstart-dataset HDF5 del warm-start (coppie stato, target). Righe extra:
                        teacher    l'allineamento codificato dai target SFT,
                                   ricostruito con lo STESSO environment del
                                   training (verifica la semantica dei target)
                        noop

Checkpoint supportati: formato GRPO (save_training_checkpoint) e formato
warm-start ({"actor_state_dict": ...}).

ATTENZIONE: se le board vengono dal file di training sono state viste in
training. Per un held-out vero passare un file diverso.

Uso (dalla root del repo):
    python eval_checkpoint.py --dataset-path datasets/fasta_files/mixed_3x30.h5 \\
        --checkpoints weights/_mini_fixed/final_NF_GRPO.pt

    python eval_checkpoint.py --warmstart-dataset <warmstart.h5> \\
        --checkpoints <dir>/warmstart/warmstart_final.pt <dir>/grpo_final.pt
"""
from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
from collections import Counter
from pathlib import Path

import h5py
import torch

import config

GAP = config.GAP_TOKEN
PAD = config.PADDING_TOKEN
MAXG = config.MAX_GAPS_PER_POS
_SKIP_DIRS = {".venv", "venv", "env", "site-packages", ".git", "__pycache__"}


# --------------------------------------------------------------------- #
# Import robusti: la struttura del repo puo' differire dalle docstring.  #
# --------------------------------------------------------------------- #
def import_symbol(symbol: str, candidates: list[str]):
    for mod in candidates:
        try:
            return getattr(importlib.import_module(mod), symbol)
        except ModuleNotFoundError as e:
            if e.name is None or not mod.startswith(e.name):
                raise                       # manca un import INTERNO: errore vero
        except AttributeError:
            pass
    for path in Path(".").rglob("*.py"):
        if _SKIP_DIRS & set(path.parts) or path.name == Path(__file__).name:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if f"def {symbol}(" in text or f"class {symbol}" in text:
            spec = importlib.util.spec_from_file_location(f"_dyn_{path.stem}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return getattr(module, symbol)
    raise ImportError(f"{symbol} non trovato nel repo")


IntegerStatePreprocessor = import_symbol(
    "IntegerStatePreprocessor", ["ppo_grpo.data.integer"])
build_grpo_agent = import_symbol(
    "build_grpo_agent", ["nf_grpo.agent.factory", "agent.factory", "factory"])
GRPOConfig = import_symbol(
    "GRPOConfig", ["nf_grpo.trainer.grpo_canonical", "grpo_canonical"])
GRPOTrainerCanonical = import_symbol(
    "GRPOTrainerCanonical", ["nf_grpo.trainer.grpo_canonical", "grpo_canonical"])
load_training_checkpoint = import_symbol(
    "load_training_checkpoint", ["nf_grpo.utils.checkpointing", "checkpointing"])
NFGRPOEnvironment = import_symbol(
    "NFGRPOEnvironment", ["nf_grpo.utils.environment", "environment"])


# --------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset-path")
    src.add_argument("--warmstart-dataset")
    p.add_argument("--checkpoints", nargs="*", default=[])
    p.add_argument("--n-boards", type=int, default=500)
    p.add_argument("--from-start", action="store_true",
                   help="Prende le prime N board invece delle ultime N.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--sample-g", type=int, default=0,
                   help="Se > 0, per ogni checkpoint campiona G rollout per board "
                        "e riporta la media e il migliore dei G (quello che vede GRPO).")
    p.add_argument("--nontrivial", action="store_true",
                   help="Solo con --warmstart-dataset: valuta solo le board in cui "
                        "il teacher inserisce almeno un gap.")
    p.add_argument("--out", default="results/phase0_eval.csv")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _slice(n_total: int, n: int, from_start: bool) -> range:
    n = min(n, n_total)
    return range(0, n) if from_start else range(n_total - n, n_total)


def batches_from_alignments(path, n, from_start, bs, pre):
    """(state, None, raw_boards) per batch, dal file di allineamenti."""
    with h5py.File(path, "r") as f:
        ds = f["alignments"]
        idx = _slice(ds.shape[0], n, from_start)
        arr = ds[idx.start:idx.stop]
    boards = [[row.tolist() for row in board] for board in arr]
    for i in range(0, len(boards), bs):
        raw = boards[i:i + bs]
        yield pre(raw, sanitize=True), None, raw


def batches_from_warmstart(path, n, from_start, bs, device, nontrivial=False):
    """(state, target, None) per batch, dal dataset di warm-start."""
    WarmStartDataset = import_symbol(
        "WarmStartDataset", ["nf_grpo.data.warmstart_dataset", "warmstart_dataset"])
    ds = WarmStartDataset(path)
    if nontrivial:
        with h5py.File(path, "r") as f:
            has_gap = (f["targets"][...] > 0).any(axis=(1, 2))
        pool = [int(i) for i in has_gap.nonzero()[0]]
        idx = pool[:n] if from_start else pool[-n:]
    else:
        idx = list(_slice(len(ds), n, from_start))
    try:
        for i in range(0, len(idx), bs):
            items = [ds[j] for j in idx[i:i + bs]]
            state = torch.stack([torch.as_tensor(s) for s, _ in items]).long().to(device)
            target = torch.stack([torch.as_tensor(t) for _, t in items]).long().to(device)
            yield state, target, None
    finally:
        if hasattr(ds, "close"):
            ds.close()


# --------------------------------------------------------------------- #
def clean_board(b: torch.Tensor) -> torch.Tensor:
    """Padding -> gap, poi taglia le colonne finali senza residui."""
    b = b.clone()
    b[b == PAD] = GAP
    occupied = (b != GAP).any(dim=0)
    if not occupied.any():
        return b[:, :0]
    last = int(occupied.nonzero().max().item())
    return b[:, :last + 1]


def official_metrics(board: torch.Tensor) -> dict:
    """Metriche GA-DPAMSA su una board (R, L) gia' pulita."""
    R, L = board.shape
    if L == 0:
        return {"SP": 0.0, "EM": 0, "CS": 0.0, "AL": 0, "ALLGAP": 0}
    a, b = board.unsqueeze(1), board.unsqueeze(0)
    is_gap = (a == GAP) | (b == GAP)
    score = torch.where(
        is_gap, float(config.GAP_PENALTY),
        torch.where(a == b, float(config.MATCH_REWARD),
                    float(config.MISMATCH_PENALTY)),
    )
    triu = torch.ones(R, R, dtype=torch.bool, device=board.device).triu(1)
    sp = float(score.sum(dim=-1)[triu].sum().item())
    no_gap = (board != GAP).all(dim=0)
    same = (board == board[0:1]).all(dim=0)
    em = int((no_gap & same).sum().item())
    allgap = int((board == GAP).all(dim=0).sum().item())
    return {"SP": sp, "EM": em, "CS": em / L, "AL": L, "ALLGAP": allgap}


# --------------------------------------------------------------------- #
def load_agent(ckpt: str, device: str):
    agent = build_grpo_agent(config, device=device)
    raw = torch.load(ckpt, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "actor_state_dict" in raw and len(raw) == 1:
        agent.actor.load_state_dict(raw["actor_state_dict"])      # warm-start
    else:
        cfg = GRPOConfig(group_size=2, grpo_epochs=1, clip_eps=0.2, kl_coef=0.0,
                         entropy_coef=0.0, ref_update_freq=10 ** 9)

        def dummy_reward(state, actions):
            return torch.zeros(actions.shape[0], device=device), {}

        trainer = GRPOTrainerCanonical(agent, dummy_reward, config=cfg, device=device)
        load_training_checkpoint(ckpt, agent=agent, ref_policy=trainer.ref_policy,
                                 grpo_config=cfg, map_location=device,
                                 strict_config=False)
    agent.actor.eval()
    return agent


def policy_fn(agent):
    @torch.no_grad()
    def act(state, target):
        mask = agent.build_mask(state)
        return agent.actor.get_distribution(state, mask=mask).mode
    return act


def noop_fn(state, target):
    return torch.zeros_like(state)


def teacher_fn(state, target):
    return target


def reference_marker(state, target):
    return None                       # segnaposto: usa le board originali


# --------------------------------------------------------------------- #
def evaluate(name, batches, act, env, device):
    tot = Counter()
    hist_res, hist_pad = Counter(), Counter()
    n = 0
    for state, target, raw in batches():
        actions = act(state, target)
        if actions is None:                                   # reference
            for board in raw:
                tot.update(official_metrics(clean_board(
                    torch.tensor(board, dtype=torch.long, device=device))))
                n += 1
            continue
        aligned = env.reconstruct_alignment(state, actions)
        for b in range(state.shape[0]):
            tot.update(official_metrics(clean_board(aligned[b])))
            n += 1
        res = state != PAD
        hist_res.update(actions[res].tolist())
        hist_pad.update(actions[~res].tolist())

    row = {"name": name}
    for k in ("SP", "EM", "CS", "AL", "ALLGAP"):
        row[k] = tot[k] / max(1, n)
    n_res = sum(hist_res.values())
    row["frac_intermedie"] = (
        sum(hist_res[k] for k in range(1, MAXG)) / n_res if n_res else float("nan")
    )
    row["hist_residui"] = {k: hist_res.get(k, 0) for k in range(MAXG + 1)}
    row["hist_pad"] = {k: hist_pad.get(k, 0) for k in range(MAXG + 1)}
    return row


@torch.no_grad()
def evaluate_sampled(name, batches, agent, env, G):
    """Campiona G rollout per board: media dei G e migliore dei G (per SP)."""
    tot_mean, tot_best = Counter(), Counter()
    n = 0
    for state, _target, _raw in batches():
        rep = state.repeat_interleave(G, dim=0)
        mask = agent.build_mask(rep)
        actions = agent.actor.get_distribution(rep, mask=mask).sample()
        aligned = env.reconstruct_alignment(rep, actions)
        for b in range(state.shape[0]):
            ms = [official_metrics(clean_board(aligned[b * G + g])) for g in range(G)]
            for m in ms:
                tot_mean.update({k: v / G for k, v in m.items()})
            tot_best.update(max(ms, key=lambda m: m["SP"]))
            n += 1
    rows = []
    for suffix, tot in ((f" [sample, G={G}]", tot_mean), (f" [best-of-{G}]", tot_best)):
        row = {"name": name + suffix}
        for k in ("SP", "EM", "CS", "AL", "ALLGAP"):
            row[k] = tot[k] / max(1, n)
        row["frac_intermedie"] = float("nan")
        row["hist_residui"], row["hist_pad"] = {}, {}
        rows.append(row)
    return rows


def main():
    args = parse_args()
    env = NFGRPOEnvironment(config, device=args.device)

    if args.dataset_path:
        pre = IntegerStatePreprocessor(config, device=args.device)

        def batches():
            return batches_from_alignments(args.dataset_path, args.n_boards,
                                           args.from_start, args.batch_size, pre)
        extra = [("reference", reference_marker), ("noop", noop_fn)]
        source = args.dataset_path
    else:
        def batches():
            return batches_from_warmstart(args.warmstart_dataset, args.n_boards,
                                          args.from_start, args.batch_size,
                                          args.device, args.nontrivial)
        extra = [("teacher", teacher_fn), ("noop", noop_fn)]
        source = args.warmstart_dataset

    print(f"board da {source}  (n={args.n_boards})  device={args.device}")
    rows = [evaluate(name, batches, fn, env, args.device) for name, fn in extra]
    for ckpt in args.checkpoints:
        agent = load_agent(ckpt, args.device)
        rows.append(evaluate(ckpt, batches, policy_fn(agent), env, args.device))
        if args.sample_g > 0:
            rows.extend(evaluate_sampled(ckpt, batches, agent, env, args.sample_g))

    print(f"\n{'name':<45} {'SP':>9} {'EM':>6} {'CS':>6} {'AL':>6} "
          f"{'ALLGAP':>7} {'interm':>7}")
    for r in rows:
        print(f"{r['name'][-45:]:<45} {r['SP']:>9.1f} {r['EM']:>6.2f} "
              f"{r['CS']:>6.3f} {r['AL']:>6.1f} {r['ALLGAP']:>7.2f} "
              f"{r['frac_intermedie']:>7.2f}")
        if r["name"] != "reference" and r["hist_residui"]:
            print(f"{'':<4}azioni residui={r['hist_residui']}  pad={r['hist_pad']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()