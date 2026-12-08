"""
Fase 0 - verifiche sul percorso GA, usando gli STESSI oggetti importati da
nf_grpo/train_nf_grpo_ga.py (non copie).

  G1  quale ga_env.py viene usato e quali funzioni chiama davvero un train_step
  G2  ogni rollout viene valutato sul parent giusto (mapping b // G)?
  G3  lo splice nel parent perde residui?
  G4  il crossover produce righe chimeriche?

Uso (dalla root del repo):
    python phase0_ga_checks.py --dataset-path datasets/fasta_files/mixed_3x30.h5
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
from collections import Counter
from pathlib import Path

import torch

import config


def load_train_module():
    """Trova train_nf_grpo_ga ovunque sia nel repo e lo importa."""
    for name in ("nf_grpo.train_nf_grpo_ga", "train_nf_grpo_ga"):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name is None or not name.startswith(e.name):
                raise                      # manca un import INTERNO: errore vero
    skip = {".venv", "venv", "env", "site-packages", ".git"}
    found = [p for p in Path(".").rglob("train_nf_grpo_ga.py")
             if not skip & set(p.parts)]
    if not found:
        raise FileNotFoundError("train_nf_grpo_ga.py non trovato nel repo")
    spec = importlib.util.spec_from_file_location("train_nf_grpo_ga", found[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = load_train_module()                        # il modulo usato dal loop
print(f"train_nf_grpo_ga caricato da: {T.__file__}")
# Il modulo ga_env ESATTO da cui il training prende GAEnvironment.
import sys
ge = sys.modules[T.GAEnvironment.__module__]

GAP = config.GAP_TOKEN
PAD = config.PADDING_TOKEN
MAXG = config.MAX_GAPS_PER_POS


def ungapped(row):
    return [t for t in row if t != GAP and t != PAD]


# --------------------------------------------------------------------- #
def instrument(calls: Counter):
    """Conta le chiamate alle funzioni di ga_env usate dal loop."""
    def wrap_fn(mod, name):
        orig = getattr(mod, name)
        def w(*a, **k):
            calls[name] += 1
            return orig(*a, **k)
        setattr(mod, name, w)

    for fn in ("_reconstruct", "_board_sp_score", "_board_cs_score"):
        wrap_fn(ge, fn)
    for m in ("reconstruct_alignment", "_splice_subboard_inplace",
              "_evolve_population", "_crossover", "_extract_worst_subboard",
              "_extract_random_subboard"):
        wrap_fn(T.GAEnvironment, m)


def g1_g2(args, seeds, device):
    print("\n[G1] Modulo e funzioni usate dal loop di train_nf_grpo_ga")
    print(f"  GAEnvironment del training : {inspect.getsourcefile(T.GAEnvironment)}")

    calls = Counter()
    instrument(calls)

    B, G, steps, evolve = 4, 4, 6, 2
    env = T.GAEnvironment(seed_boards=seeds, population_size=8, device=device,
                          evolve_freq=evolve, mode="sp", rng_seed=0,
                          sub_extraction="worst")

    # G2: controlla che il rollout b corrisponda alla sotto-board b // G.
    mismatch = {"n": 0, "tot": 0}
    orig_reset, orig_eval = env.reset_state, env.evaluate_batch
    last_state = {}

    def reset_state(bs):
        s = orig_reset(bs)
        last_state["s"] = s
        return s

    def evaluate_batch(raw, gc):
        s = last_state["s"]
        g = raw.shape[0] // s.shape[0]
        for b in range(raw.shape[0]):
            mismatch["tot"] += 1
            if not torch.equal(raw[b], s[b // g]):
                mismatch["n"] += 1
        return orig_eval(raw, gc)

    env.reset_state, env.evaluate_batch = reset_state, evaluate_batch

    agent = T.build_grpo_agent(config, device=device)
    cfg = T.GRPOConfig(group_size=G, grpo_epochs=1, clip_eps=0.2, kl_coef=0.1,
                       kl_coef_warmstart=0.0, entropy_coef=0.01,
                       ref_update_freq=1000, grad_clip_norm=1.0,
                       min_group_std=1e-8)

    def reward_fn_ga(state, actions):                  # identica allo script
        rewards, metrics = env.evaluate_batch(state, actions)
        all_zero = (actions == 0).all(dim=(1, 2)).float()
        return rewards - 20.0 * all_zero, metrics

    trainer = T.GRPOTrainerCanonical(agent, reward_fn_ga, config=cfg, device=device)
    for _ in range(steps):
        trainer.train_step(env.reset_state(B))

    print(f"  chiamate in {steps} train_step (evolve ogni {evolve}):")
    for k, v in sorted(calls.items()):
        print(f"    {k:<28} {v}")
    print("  reconstruct_alignment vettorizzato usato:",
          "SI" if calls["reconstruct_alignment"] else "NO")

    print("\n[G2] Mapping rollout -> parent")
    print(f"  rollout con stato diverso da quello del proprio parent: "
          f"{mismatch['n']}/{mismatch['tot']}")
    return env


def g3(env, n_parents=20):
    print("\n[G3] Lo splice conserva i residui del parent?")
    for label, k in (("noop (0)", 0), ("1 gap/slot", 1), (f"{MAXG} gap/slot", MAXG)):
        rows_lost, res_lost = 0, 0
        for pid in range(min(n_parents, len(env.population))):
            parent = env.population[pid]
            sub, rng = env._extract_worst_subboard(pid)
            raw_rows = [ungapped(r) for r in sub]
            gap_mat = [[k] * len(r) for r in sub]
            mutated = ge._reconstruct(raw_rows, gap_mat)
            tmp = [list(r) for r in parent]
            env._splice_subboard_inplace(tmp, rng, mutated)
            for r in range(len(parent)):
                before, after = ungapped(parent[r]), ungapped(tmp[r])
                if before != after:
                    rows_lost += 1
                    res_lost += len(before) - len(after)
        print(f"  {label:<12}: righe alterate={rows_lost}  "
              f"residui persi totali={res_lost}")


def g4(env, n_pairs=50):
    print("\n[G4] Il crossover produce righe chimeriche?")
    stats = Counter()
    pop = env.population
    for i in range(n_pairs):
        a, b = pop[i % len(pop)], pop[(i * 7 + 3) % len(pop)]
        same_seed = all(ungapped(x) == ungapped(y) for x, y in zip(a, b))
        child = env._crossover(a, b)
        for r in range(len(child)):
            c = ungapped(child[r])
            ok = c == ungapped(a[r]) or c == ungapped(b[r])
            stats[("stessa seed" if same_seed else "seed diverse", ok)] += 1
    for (kind, ok), v in sorted(stats.items()):
        print(f"  {kind:<13} righe {'integre   ' if ok else 'chimeriche'}: {v}")


# --------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    seeds = T.load_seed_boards(args.dataset_path, max_boards=2000)
    env = g1_g2(args, seeds, args.device)
    g3(env)
    g4(env)


if __name__ == "__main__":
    main()