"""
Drop-in replacement for `GA.mutation` that supports the new agents:

  * 'grpo'     -> nf_grpo.agent.factory.build_grpo_agent  (one-shot gap matrix)
  * 'ssw'      -> nf_grpo backbone + aggregator           (hard-NW alignment)

Usage (monkey-patch GA at runtime, no edits to GA.py on disk):
--------------------------------------------------------------
    from ga_mutation_unified import patch_ga_mutation
    patch_ga_mutation(
        agent_kind='grpo',
        ckpt_path='weights/grpo_synth/final_NF_GRPO.pt',
        device='cuda',
    )
    from mainGA import inference
    inference(...)

The mutation operator remains: pick worst sub-board, mutate it, write
back. Only the "how to mutate" changes per agent kind.
"""
from __future__ import annotations

import os
from typing import Callable

import numpy as np
import torch

import config
import utils
import GA as ga_module


# ===================================================================== #
GAP_TOKEN = getattr(config, "GAP_TOKEN", 5)
PAD_TOKEN = getattr(config, "PADDING_TOKEN", 0)


def _strip_gaps_pad(sub_board: list[list[int]]) -> list[list[int]]:
    """Remove gap and pad tokens; we want raw sequences for re-alignment."""
    return [
        [t for t in row if t != GAP_TOKEN and t != PAD_TOKEN]
        for row in sub_board
    ]


def _pad_to_length(seq: list[int], L: int, pad: int = PAD_TOKEN) -> list[int]:
    if len(seq) >= L:
        return seq[:L]
    return seq + [pad] * (L - len(seq))


# --------------------------------------------------------------------- #
# GRPO mutator (uses the project's factory + checkpoint loader).        #
# --------------------------------------------------------------------- #
def _build_grpo_mutator(ckpt_path: str, device: str = "cpu") -> Callable:
    """
    GRPO mutator: predict a gap matrix with the agent and reconstruct
    the aligned sub-board manually (no dependency on legacy Environment).

    Supports checkpoint formats: {'actor_state': ...}, {'actor': ...},
    {'actor_state_dict': ...}, or a raw state_dict.

    Reconstruction logic mirrors the new Environment.reconstruct_alignment:
    for each row r and each input position i, append raw[r][i] then
    `gap_matrix[r][i]` gap tokens. All rows are then padded to equal
    length with gap tokens.
    """
    from nf_grpo.agent.factory import build_grpo_agent

    agent = build_grpo_agent(config, device=device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "actor_state" in ckpt:
        actor_sd = ckpt["actor_state"]
    elif isinstance(ckpt, dict) and "actor" in ckpt:
        actor_sd = ckpt["actor"]
    elif isinstance(ckpt, dict) and "actor_state_dict" in ckpt:
        actor_sd = ckpt["actor_state_dict"]
    else:
        actor_sd = ckpt
    agent.actor.load_state_dict(actor_sd)
    agent.eval()

    R = config.AGENT_WINDOW_ROW
    L = config.AGENT_WINDOW_COLUMN

    def _reconstruct(raw_rows: list[list[int]],
                     gap_matrix: list[list[int]]) -> list[list[int]]:
        """Insert gaps after each nucleotide; pad all rows to same length."""
        built = []
        for r, raw_seq in enumerate(raw_rows):
            row_gaps = gap_matrix[r] if r < len(gap_matrix) else [0] * len(raw_seq)
            seq = []
            limit = min(len(raw_seq), len(row_gaps))
            for i in range(limit):
                seq.append(raw_seq[i])
                n_gaps = int(row_gaps[i])
                if n_gaps > 0:
                    seq.extend([GAP_TOKEN] * n_gaps)
            built.append(seq)
        max_len = max((len(s) for s in built), default=0)
        for s in built:
            if len(s) < max_len:
                s.extend([GAP_TOKEN] * (max_len - len(s)))
        return built

    def mutate(sub_board):
        raw_rows = _strip_gaps_pad(sub_board)[:R]
        raw_lens = [len(r) for r in raw_rows]
        if not raw_rows or all(len(r) < 2 for r in raw_rows):
            return sub_board

        padded = [_pad_to_length(r, L) for r in raw_rows]
        while len(padded) < R:
            padded.append([PAD_TOKEN] * L)

        state = np.asarray(padded, dtype=np.int64)[None, ...]
        action = agent.get_action(state, deterministic=True)
        gap_matrix = action[0].tolist()

        aligned = _reconstruct(raw_rows, gap_matrix[:len(raw_rows)])

        # print(f"[DBG] raw_lens={raw_lens}  "
        #       f"gap_per_row={[sum(g) for g in gap_matrix[:len(raw_rows)]]}  "
        #       f"aligned_lens={[len(r) for r in aligned]}")

        while len(aligned) < R:
            aligned.append([GAP_TOKEN] * (len(aligned[0]) if aligned else L))
        return aligned

    return mutate


# --------------------------------------------------------------------- #
# SSW mutator                                                           #
# --------------------------------------------------------------------- #
def _build_ssw_mutator(ckpt_path: str, device: str = "cpu") -> Callable:
    """
    Load SSW backbone + aggregator. Star alignment vs row 0:
        1. Hard-NW(row 0, row j) for each j>0.
        2. Progressive merge: any new gap column inserted in row 0 is
           propagated to all already-aligned rows.
    """
    from nf_grpo.agent.backbone.msa_transformer import MSATransformerBackbone
    from nf_grpo.ssw.aggregator import MSAPairwiseAggregator
    from nf_grpo.ssw.soft_sw import hard_nw_align

    R = config.AGENT_WINDOW_ROW
    L = config.AGENT_WINDOW_COLUMN
    L_max = L + 16
    vocab = getattr(config, "VOCAB_SIZE", 7)

    backbone = MSATransformerBackbone(
        vocab_size=vocab + 1, num_rows=R, max_len=L_max,
        d_model=getattr(config, "D_MODEL", 128),
        n_layers=3, n_heads=4, d_ff=512, dropout=0.0,
        padding_idx=PAD_TOKEN,
    )
    aggregator = MSAPairwiseAggregator(
        d_in=getattr(config, "D_MODEL", 128),
        d_proj=None, gap_open=4.0, gap_extend=1.0,
    )

    ckpt = torch.load(ckpt_path, map_location=device)
    backbone.load_state_dict(ckpt["backbone_state_dict"])
    aggregator.load_state_dict(ckpt["aggregator_state_dict"])
    backbone.to(device).eval()
    aggregator.to(device).eval()

    def mutate(sub_board: list[list[int]]) -> list[list[int]]:
        raw_rows = _strip_gaps_pad(sub_board)
        R_local = min(R, len(raw_rows))
        if R_local < 2:
            return sub_board    # nothing to align

        padded = [_pad_to_length(r, L) for r in raw_rows[:R_local]]
        while len(padded) < R:
            padded.append([PAD_TOKEN] * L)
        state = torch.tensor(padded, dtype=torch.long,
                             device=device).unsqueeze(0)        # (1, R, L)

        with torch.no_grad():
            emb = backbone(state)                               # (1, R, L, d)

        # Star alignment vs row 0.
        aligned: list[list[int]] = [list(raw_rows[0])]

        for j in range(1, R_local):
            with torch.no_grad():
                sim = aggregator.similarity(emb[:, 0], emb[:, j])
                _, ops_per_b = hard_nw_align(
                    sim, gap_open=aggregator.gap_open,
                    gap_extend=aggregator.gap_extend,
                )
            ops = ops_per_b[0]

            new_row0: list[int] = []
            new_rowj: list[int] = []
            ix = iy = 0
            seq0 = raw_rows[0]
            seqj = raw_rows[j]
            for op, _meta in ops:
                if op == 0:                                     # M
                    if ix < len(seq0) and iy < len(seqj):
                        new_row0.append(seq0[ix]); ix += 1
                        new_rowj.append(seqj[iy]); iy += 1
                elif op == 1:                                   # X gap-in-y
                    if ix < len(seq0):
                        new_row0.append(seq0[ix]); ix += 1
                        new_rowj.append(GAP_TOKEN)
                else:                                           # Y gap-in-x
                    if iy < len(seqj):
                        new_row0.append(GAP_TOKEN)
                        new_rowj.append(seqj[iy]); iy += 1
            while ix < len(seq0):
                new_row0.append(seq0[ix]); new_rowj.append(GAP_TOKEN); ix += 1
            while iy < len(seqj):
                new_row0.append(GAP_TOKEN); new_rowj.append(seqj[iy]); iy += 1

            # Propagate inserted gap columns of row-0 to all aligned rows.
            old0 = aligned[0]
            propagated = [list() for _ in aligned]
            i_old = 0
            for new_tok in new_row0:
                if new_tok == GAP_TOKEN and (
                    i_old >= len(old0) or old0[i_old] != GAP_TOKEN
                ):
                    for r in range(len(aligned)):
                        propagated[r].append(GAP_TOKEN)
                else:
                    for r in range(len(aligned)):
                        if i_old < len(old0):
                            propagated[r].append(aligned[r][i_old])
                        else:
                            propagated[r].append(GAP_TOKEN)
                    i_old += 1
            aligned = propagated
            aligned.append(new_rowj)

        max_len = max(len(r) for r in aligned)
        for r in aligned:
            if len(r) < max_len:
                r.extend([GAP_TOKEN] * (max_len - len(r)))
        while len(aligned) < R:
            aligned.append([GAP_TOKEN] * max_len)
        return aligned

    return mutate


# --------------------------------------------------------------------- #
# Patcher                                                               #
# --------------------------------------------------------------------- #
def patch_ga_mutation(
    agent_kind: str,
    ckpt_path: str,
    device: str = "cpu",
) -> None:
    """
    Replace `GA.mutation` in-place with a version that calls the
    selected agent. Idempotent.
    """
    if agent_kind in ("grpo", "ppo"):
        mutator = _build_grpo_mutator(ckpt_path, device=device)
    elif agent_kind == "ssw":
        mutator = _build_ssw_mutator(ckpt_path, device=device)
    else:
        raise ValueError(
            f"Unsupported agent_kind={agent_kind!r}. "
            f"Expected 'grpo', 'ppo', or 'ssw'."
        )

    R = config.AGENT_WINDOW_ROW
    L = config.AGENT_WINDOW_COLUMN

    def _new_mutation(self, model_path: str) -> None:
        # `model_path` is ignored: ckpt is captured in the closure above.
        num_to_mutate = max(
            1, round(len(self.population) * config.MUTATION_RATE)
        )

        if self.mode in {"sp", "cs"}:
            sorted_pop = sorted(
                enumerate(self.population_score),
                key=lambda x: x[1][1], reverse=True,
            )
        else:
            sorted_pop = sorted(
                enumerate(self.population_score),
                key=lambda x: (x[1][1], x[1][2]), reverse=True,
            )
        positions = [pos for pos, _ in sorted_pop[:num_to_mutate]]

        #if not hasattr(self, '_mutation_call_count'):
        #    self._mutation_call_count = 0
        #self._mutation_call_count += len(positions)

        for index in positions:
            if index >= len(self.population):
                continue

            individual = self.population[index]
            score, worst_range = utils.calculate_worst_fitted_sub_board(
                individual, self.mode
            )
            from_row, to_row, from_column, to_column = worst_range

            row_genes = individual[from_row:to_row]
            sub_board: list[list[int]] = []

            while len(row_genes) < R:
                row_genes.append([GAP_TOKEN] * L)

            for genes in row_genes:
                sub_genes = genes[from_column:to_column]
                while len(sub_genes) < L:
                    sub_genes.append(GAP_TOKEN)
                sub_board.append(sub_genes)

            try:
                #print(f"[DBG mutator] sub_board_len={len(sub_board[0])} sub_rows={len(sub_board)}") #debug
                #sub_before = [list(r) for r in sub_board] #debug
                aligned = mutator(sub_board)
                #same = (sub_before == aligned[:len(sub_before)]) #debug
                #print(f"[DBG mutator] aligned_len={max(len(r) for r in aligned)} same_as_input={same}") #debug
            except Exception as e:
                print(f"[GA.mutation] mutator failed: {e!r}")
                continue

            target_w = to_column - from_column

            # Don't truncate the alignment: insert mutated subblock
            # AND propagate the gap-induced column expansion to the
            # rest of the parent. Mirror the GA-DPAMSA logic.
            new_w = max(len(r) for r in aligned)
            if new_w > target_w:
                # The agent inserted gaps -> the parent grows in width.
                # Pad all OTHER rows with gaps in the same column range.
                pad_extra = new_w - target_w
                for ridx, row in enumerate(individual):
                    if from_row <= ridx < to_row:
                        continue  # will be replaced below
                    # Insert gaps at `to_column` in this row.
                    row[to_column:to_column] = [GAP_TOKEN] * pad_extra
                target_w = new_w

            # Now place the mutated rows into the (possibly widened) parent.

            for idx in range(len(row_genes)):
                seq = aligned[idx] if idx < len(aligned) else [GAP_TOKEN] * target_w
                if len(seq) < target_w:
                    seq = seq + [GAP_TOKEN] * (target_w - len(seq))

                old_row = row_genes[idx]
                prefix = old_row[:from_column]
                suffix = old_row[to_column:]  # tutto dopo la sub-board originale
                row_genes[idx] = prefix + list(seq[:target_w]) + suffix

            individual[from_row:to_row] = row_genes

            #print(f"[DBG post] individual row lens: {[len(r) for r in individual]}")

    ga_module.GA.mutation = _new_mutation
    print(f"[ga_mutation_unified] GA.mutation patched -> {agent_kind} "
          f"(ckpt: {ckpt_path}, device: {device})")