"""
Fase 0 - test sull'environment e sull'adapter.

Controlla:
  T1  ricostruzione: l'azione k inserisce esattamente k gap
  T2  accoppiamento: il reward di una board dipende dalle altre board del batch?
  T3  spostamento identico su tutte le righe: e' davvero penalizzato?
      (da sola vs dentro un batch con una board "larga")
  T4  le azioni sugli slot di padding cambiano il reward?
  T5  la mask impedisce azioni != 0 sugli slot di padding?
  T6  mapping dell'adapter: logit favorevoli alla classe k -> mode == k?

Uso (dalla root del repo):
    python phase0_env_tests.py
"""
from __future__ import annotations

import torch

import config
from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.utils.environment import NFGRPOEnvironment

A, T, C, G = 1, 2, 3, 4
GAP = config.GAP_TOKEN
PAD = config.PADDING_TOKEN
MAXG = config.MAX_GAPS_PER_POS
DEV = "cuda" if torch.cuda.is_available() else "cpu"

env = NFGRPOEnvironment(config, device=DEV)

BOARD = [[A, C, G, T, A, C]] * 3
BOARD_PAD = [[A, C, G, T, A, C], [A, C, G, T, A, C], [A, C, G, T, PAD, PAD]]


def t(x):
    return torch.tensor(x, dtype=torch.long, device=DEV)


def reward(raw, acts):
    return env.evaluate_batch(raw, acts)[0]


def widener_like(raw):
    """Board 'larga': MAXG gap su ogni slot -> allarga il canvas del batch."""
    return torch.full_like(raw, MAXG)


# --------------------------------------------------------------------- #
def test_reconstruction():
    print("\n[T1] Ricostruzione: azione k -> k gap")
    raw = t([BOARD])
    ok = True
    for k in range(MAXG + 1):
        acts = torch.zeros_like(raw)
        acts[0, 1, 2] = k
        row = env.reconstruct_alignment(raw, acts)[0, 1].tolist()
        expected = [A, C] + [GAP] * k + [G, T, A, C]
        good = row == expected
        ok &= good
        print(f"  azione {k}: {'OK  ' if good else 'FAIL'} riga={row}")
    return ok


def test_coupling():
    print("\n[T2] Accoppiamento tra board dello stesso batch")
    raw = t([BOARD])
    zeros = torch.zeros_like(raw)
    r_alone = reward(raw, zeros)[0].item()
    raw2 = torch.cat([raw, raw])
    r_batch = reward(raw2, torch.cat([zeros, widener_like(raw)]))[0].item()
    print(f"  stessa board, stesse azioni: da sola={r_alone:+.1f}  "
          f"con una board larga nel batch={r_batch:+.1f}")
    coupled = abs(r_alone - r_batch) > 1e-6
    print("  -> ACCOPPIATO: il reward dipende dalle altre board" if coupled
          else "  -> indipendente")
    return not coupled


def test_identical_shift():
    print("\n[T3] Spostamento identico su tutte le righe (2 gap in colonna 2)")
    raw = t([BOARD])
    zeros = torch.zeros_like(raw)
    shift = zeros.clone()
    shift[0, :, 2] = 2
    d_alone = (reward(raw, shift) - reward(raw, zeros))[0].item()

    raw2 = torch.cat([raw, raw])
    w = widener_like(raw)
    d_batch = (reward(raw2, torch.cat([shift, w]))
               - reward(raw2, torch.cat([zeros, w])))[0].item()
    print(f"  delta reward da sola        = {d_alone:+.1f} "
          f"(atteso 2 x all_gap_penalty = {2 * env.all_gap_column_penalty:+.1f})")
    print(f"  delta reward in batch largo = {d_batch:+.1f} "
          f"(se 0: la penalita' e' neutralizzata dalle colonne finali)")
    return abs(d_batch) > 1e-6


def test_pad_actions():
    print("\n[T4] Azioni sugli slot di padding")
    raw = t([BOARD_PAD])
    zeros = torch.zeros_like(raw)
    on_pad = zeros.clone()
    on_pad[raw == PAD] = MAXG
    d_alone = (reward(raw, on_pad) - reward(raw, zeros))[0].item()
    raw2 = torch.cat([raw, raw])
    w = widener_like(raw)
    d_batch = (reward(raw2, torch.cat([on_pad, w]))
               - reward(raw2, torch.cat([zeros, w])))[0].item()
    print(f"  delta reward (azione {MAXG} sui pad): da sola={d_alone:+.1f}  "
          f"in batch largo={d_batch:+.1f}")
    print("  -> le azioni sui pad influenzano il reward"
          if abs(d_alone) > 1e-6 or abs(d_batch) > 1e-6
          else "  -> le azioni sui pad sono irrilevanti per il reward")


def _probs(dist):
    base = dist
    while not hasattr(base, "probs") and hasattr(base, "base_dist"):
        base = base.base_dist
    return base.probs


@torch.no_grad()
def test_mask_on_pads(agent):
    print("\n[T5] La mask blocca le azioni sui pad? (policy a init random)")
    raw = t([BOARD_PAD])
    mask = agent.build_mask(raw)
    dist = agent.actor.get_distribution(raw, mask=mask)
    probs = _probs(dist)
    print(f"  shape probs={tuple(probs.shape)}  shape mask={tuple(mask.shape)}")
    print(f"  probs slot residuo (riga 2, col 0) = "
          f"{[round(p, 3) for p in probs[0, 2, 0].tolist()]}")
    print(f"  probs slot pad     (riga 2, col 4) = "
          f"{[round(p, 3) for p in probs[0, 2, 4].tolist()]}")
    samples = torch.stack([dist.sample() for _ in range(200)])
    frac = (samples[:, 0][:, raw[0] == PAD] != 0).float().mean().item()
    print(f"  frazione di azioni != 0 campionate sui pad = {frac:.3f}")
    print("  -> i pad NON sono mascherati" if frac > 0
          else "  -> i pad sono forzati a 0")


@torch.no_grad()
def test_adapter_mapping(agent):
    print("\n[T6] Mapping adapter: logit favorevoli alla classe k -> mode")
    raw = t([BOARD])
    mask = agent.build_mask(raw)
    K = agent.actor.adapter.logit_dim
    print(f"  logit_dim = {K} (atteso {MAXG + 1})")
    ok = True
    for k in range(K):
        logits = torch.full((1, 3, len(BOARD[0]), K), -10.0, device=DEV)
        logits[..., k] = 10.0
        mode = agent.actor.adapter.logits_to_dist(logits, attention_mask=mask).mode
        vals = sorted(set(mode[raw != PAD].tolist()))
        good = vals == [k]
        ok &= good
        print(f"  classe {k}: mode={vals} {'OK' if good else 'FAIL'}")
    return ok


# --------------------------------------------------------------------- #
def main():
    print(f"device={DEV}  gap_open={env.gap_open_penalty}  "
          f"gap_extend={env.gap_extend_penalty}  "
          f"all_gap_column_penalty={env.all_gap_column_penalty}")

    tests = [("T1", test_reconstruction), ("T2", test_coupling),
             ("T3", test_identical_shift), ("T4", test_pad_actions)]
    for name, fn in tests:
        try:
            fn()
        except Exception as e:
            print(f"  [{name}] ERRORE: {type(e).__name__}: {e}")

    agent = build_grpo_agent(config, device=DEV)
    agent.actor.eval()
    for name, fn in [("T5", test_mask_on_pads), ("T6", test_adapter_mapping)]:
        try:
            fn(agent)
        except Exception as e:
            print(f"  [{name}] ERRORE: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()