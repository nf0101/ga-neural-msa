"""
GA-in-the-loop environment for GRPO training.

Maintains a population of "parent" boards. Each call to `evaluate_batch`:
  1. Picks `batch_size` parent boards from the population.
  2. Extracts the worst-fitted sub-board (3xL) from each parent.
  3. Receives the agent's gap matrix (B*G rollouts, since the trainer
     repeat-interleaves each pending slot G times).
  4. Reconstructs each mutated sub-board, splices it into a TEMPORARY
     parent copy, and computes the new SP. Reward = ΔSP.
  5. For each pending slot (B groups), commits to the population ONLY
     the best-of-G mutation, AND only if its ΔSP > 0.
  6. Periodically (every `evolve_freq` calls) runs a simple NSGA-II
     selection + crossover step over the population.

Drop-in compatible signature with VectorizedEnvironment.evaluate_batch:
    (raw_seqs, gap_counts) -> (rewards, metrics)

`raw_seqs` is IGNORED here. We use the sub-boards drawn by the most
recent `reset_state()` call (the agent has already seen them).
"""
from __future__ import annotations

import random

import numpy as np
import torch

import config
import utils

GAP_TOKEN = getattr(config, "GAP_TOKEN", 5)
PAD_TOKEN = getattr(config, "PADDING_TOKEN", 0)


# --------------------------------------------------------------------- #
def _strip_gaps_pad(row: list[int]) -> list[int]:
    return [t for t in row if t != GAP_TOKEN and t != PAD_TOKEN]


def _pad_to(seq: list[int], L: int, tok: int = PAD_TOKEN) -> list[int]:
    if len(seq) >= L:
        return seq[:L]
    return seq + [tok] * (L - len(seq))


def _reconstruct(raw_rows: list[list[int]],
                 gap_matrix: list[list[int]]) -> list[list[int]]:
    """Insert gaps after each nucleotide; pad rows to equal length."""
    built = []
    for r, raw_seq in enumerate(raw_rows):
        row_gaps = gap_matrix[r] if r < len(gap_matrix) else [0] * len(raw_seq)
        seq = []
        limit = min(len(raw_seq), len(row_gaps))
        for i in range(limit):
            seq.append(raw_seq[i])
            n = int(row_gaps[i])
            if n > 0:
                seq.extend([GAP_TOKEN] * n)
        built.append(seq)
    max_len = max((len(s) for s in built), default=0)
    for s in built:
        if len(s) < max_len:
            s.extend([GAP_TOKEN] * (max_len - len(s)))
    return built

def _board_cs_score(board: list[list[int]]) -> float:
    """Column Score: fraction of columns where all rows have the same non-gap token."""
    if not board or not board[0]:
        return 0.0
    n_rows = len(board)
    n_cols = len(board[0])
    if n_rows < 2:
        return 0.0
    matches = 0
    for c in range(n_cols):
        col = [board[r][c] for r in range(n_rows)]
        if col[0] != GAP_TOKEN and all(x == col[0] for x in col):
            matches += 1
    return matches / n_cols

def _board_sp_score(board: list[list[int]]) -> float:
    """Project SP score on a list-of-list board with gaps already inserted."""
    if not board:
        return 0.0
    L = max(len(r) for r in board)
    rows = [r + [GAP_TOKEN] * (L - len(r)) for r in board]
    match = float(getattr(config, "MATCH_REWARD", 4.0))
    mismatch = float(getattr(config, "MISMATCH_PENALTY", -4.0))
    gap = float(getattr(config, "GAP_PENALTY", -4.0))
    score = 0.0
    for k in range(L):
        col = [r[k] for r in rows]
        for i in range(len(col) - 1):
            for j in range(i + 1, len(col)):
                a, b = col[i], col[j]
                if (a == GAP_TOKEN or b == GAP_TOKEN
                        or a == PAD_TOKEN or b == PAD_TOKEN):
                    score += gap
                elif a == b:
                    score += match
                else:
                    score += mismatch
    return score


# --------------------------------------------------------------------- #
class GAEnvironment:
    """
    GA-in-the-loop environment.

    Args:
        seed_boards: list of initial boards (each: list of R sequences,
            already gapped/padded to equal length).
        population_size: how many parent boards to keep alive.
        sub_R, sub_L: sub-board dimensions the agent operates on.
        device: tensor device for outputs.
        evolve_freq: every N calls to evaluate_batch, run an NSGA-II
            selection + crossover step.
        mode: 'sp', 'cs', or 'mo'.
        rng_seed: reproducibility.
    """

    def __init__(
        self,
        seed_boards: list[list[list[int]]],
        population_size: int = 32,
        sub_R: int | None = None,
        sub_L: int | None = None,
        device: str = "cuda",
        evolve_freq: int = 200,
        mode: str = "sp",
        rng_seed: int = 42,
        stall_patience: int = 20,
        sub_extraction: str = "worst"
    ):
        if population_size <= 0:
            raise ValueError("population_size must be positive")
        if not seed_boards:
            raise ValueError("seed_boards must be non-empty")

        self.sub_R = sub_R if sub_R is not None else config.AGENT_WINDOW_ROW
        self.sub_L = sub_L if sub_L is not None else config.AGENT_WINDOW_COLUMN
        self.device = device
        self.evolve_freq = int(evolve_freq)
        self.mode = mode
        self.rng = random.Random(rng_seed)
        np.random.seed(rng_seed)

        self.population: list[list[list[int]]] = []
        for _ in range(population_size):
            src = self.rng.choice(seed_boards)
            self.population.append([list(row) for row in src])
        self._cached_scores = [_board_sp_score(b) for b in self.population]
        self._baseline_scores = list(self._cached_scores)
        self.stall_patience = int(stall_patience)
        self._picks_since_gain = [0] * len(self.population)
        self._n_reseeded = 0
        self._seed_pool = seed_boards
        self._step_count = 0
        self.sub_extraction = sub_extraction
        self._pending_parents: list[int] = []
        self._pending_ranges: list[tuple[int, int, int, int]] = []
        self._pending_sp_before: list[float] = []

    # ------------------------------------------------------------------ #
    def _pick_parents(self, n: int) -> list[int]:
        N = len(self.population)
        if n <= N:
            return self.rng.sample(range(N), n)  # senza ripetizioni
        return [self.rng.randrange(N) for _ in range(n)]

    def _extract_worst_subboard(
        self, parent_idx: int
    ) -> tuple[list[list[int]], tuple[int, int, int, int]]:
        parent = self.population[parent_idx]
        try:
            _, worst_range = utils.calculate_worst_fitted_sub_board(
                parent, self.mode
            )
        except Exception:
            worst_range = (0, self.sub_R, 0, self.sub_L)

        from_row, to_row, from_col, to_col = worst_range
        sub_board = []
        for r in range(from_row, min(to_row, len(parent))):
            row = parent[r][from_col:to_col]
            # Sanitize: remove GAP_TOKEN, pad right with PAD_TOKEN.
            row = [t for t in row if t != GAP_TOKEN]
            if len(row) < self.sub_L:
                row = row + [PAD_TOKEN] * (self.sub_L - len(row))
            sub_board.append(row[:self.sub_L])
        while len(sub_board) < self.sub_R:
            sub_board.append([PAD_TOKEN] * self.sub_L)
        return sub_board, worst_range

    def reconstruct_alignment(
            self, raw_seqs: torch.Tensor, gap_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized scatter: same logic as VectorizedEnvironment."""
        B, R, L = raw_seqs.shape
        shifts = torch.cumsum(gap_counts, dim=2)
        original_idx = torch.arange(L, device=raw_seqs.device).view(1, 1, L)
        final_idx = original_idx + shifts
        max_len = int(final_idx.max().item()) + 1
        canvas = torch.full(
            (B, R, max_len), GAP_TOKEN,
            device=raw_seqs.device, dtype=torch.long,
        )
        canvas.scatter_(2, final_idx, raw_seqs)
        return canvas

    def _splice_subboard_inplace(self, parent, worst_range, new_subblock):
        from_row, to_row, from_col, to_col = worst_range
        rows_in_range = list(range(from_row, min(to_row, len(parent))))
        new_w = max([to_col - from_col] + [len(r) for r in new_subblock])
        for r_idx in range(len(parent)):
            k = r_idx - from_row
            if r_idx in rows_in_range and k < len(new_subblock):
                block = list(new_subblock[k])
            else:
                block = parent[r_idx][from_col:to_col]
            block = block + [GAP_TOKEN] * (new_w - len(block))
            parent[r_idx] = parent[r_idx][:from_col] + block + parent[r_idx][to_col:]

    def _extract_random_subboard(self, parent: list[list[int]]) -> tuple:
        """
        Random sub-board extraction: pick a random R x L window from the
        parent. Diversifies the state distribution seen by the agent
        compared to always picking the worst-fitted region.
        """
        R = self.sub_R
        L = self.sub_L
        n_rows = len(parent)
        n_cols = len(parent[0]) if parent else 0

        from_row = self.rng.randint(0, max(0, n_rows - R))
        to_row = from_row + R
        from_col = self.rng.randint(0, max(0, n_cols - L))
        to_col = from_col + L

        sub = []
        for r in range(from_row, min(to_row, n_rows)):
            row = parent[r][from_col:to_col]
            row = [t for t in row if t != GAP_TOKEN]
            if len(row) < L:
                row = row + [PAD_TOKEN] * (L - len(row))
            sub.append(row[:L])
        while len(sub) < R:
            sub.append([PAD_TOKEN] * L)
        return sub, (from_row, to_row, from_col, to_col)

    # ------------------------------------------------------------------ #
    def reset_state(self, batch_size: int) -> torch.Tensor:
        self._pending_parents = self._pick_parents(batch_size)

        # Anti-saturation: replace saturated parents BEFORE extracting state.
        self._n_reseeded = 0
        for pid in self._pending_parents:
            if self._picks_since_gain[pid] >= self.stall_patience:
                seed = self.rng.choice(self._seed_pool)
                self.population[pid] = [list(row) for row in seed]
                self._cached_scores[pid] = _board_sp_score(self.population[pid])
                self._baseline_scores[pid] = self._cached_scores[pid]
                self._picks_since_gain[pid] = 0
                self._n_reseeded += 1

        self._pending_ranges = []
        self._pending_sp_before = []

        rows = []
        for pid in self._pending_parents:
            sub, rng = self._extract_worst_subboard(pid)
            self._pending_ranges.append(rng)
            self._pending_sp_before.append(self._cached_scores[pid])
            rows.append(sub)

        arr = np.asarray(rows, dtype=np.int64)
        return torch.from_numpy(arr).to(self.device)

    # ------------------------------------------------------------------ #
    def evaluate_batch(
        self,
        raw_seqs: torch.Tensor,
        gap_counts: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute per-rollout reward = ΔSP on a TEMPORARY parent copy.

        Then commit ONLY the best-of-G mutation per pending slot, AND only
        if its ΔSP > 0. This prevents the population from being polluted
        by exploratory rollouts.

        The trainer expanded each pending slot G times via
        repeat_interleave; we infer G = BG / n_pending here.
        """
        if not self._pending_parents:
            raise RuntimeError(
                "evaluate_batch called before reset_state(). "
                "Each batch must call reset_state() first."
            )
        if self._step_count < 3:
            print(f"[DBG-PRE] step={self._step_count} "
                  f"pop_mean={float(np.mean(self._cached_scores)):.1f} "
                  f"pop_max={float(np.max(self._cached_scores)):.1f}")


        gc_cpu = gap_counts.detach().cpu().numpy()
        rs_cpu = raw_seqs.detach().cpu().numpy()
        BG, R, L = gc_cpu.shape

        n_pending = len(self._pending_parents)
        if BG % n_pending != 0:
            raise RuntimeError(
                f"Rollouts BG={BG} not divisible by pending B={n_pending}"
            )
        G = BG // n_pending

        rewards = np.zeros(BG, dtype=np.float32)
        deltas_per_pending: list[list[float]] = [[] for _ in range(n_pending)]
        sp_after_per_pending: list[list[float]] = [[] for _ in range(n_pending)]
        best_parent_per_pending: list[list[list[int]] | None] = [None] * n_pending
        best_delta_per_pending: list[float] = [-1e18] * n_pending

        for b in range(BG):
            pending_idx = b // G            # repeat_interleave order
            pid = self._pending_parents[pending_idx]
            rng = self._pending_ranges[pending_idx]
            sp_before = self._pending_sp_before[pending_idx]

            # Reconstruct mutated sub-board.
            raw_rows = []
            for r in range(R):
                row = rs_cpu[b, r].tolist()
                row = _strip_gaps_pad(row)
                raw_rows.append(row)
            gap_mat = gc_cpu[b].tolist()
            mutated_sub = _reconstruct(raw_rows, gap_mat)

            # Apply to a TEMP copy of the parent (not the population).
            tmp_parent = [list(row) for row in self.population[pid]]
            self._splice_subboard_inplace(tmp_parent, rng, mutated_sub)

            # ottimizza sp -> da rendere selezionabile
            # sp_after = _board_sp_score(tmp_parent)
            # cs_after = _board_cs_score(tmp_parent)
            # n_gaps = sum(1 for row in tmp_parent for t in row if t == GAP_TOKEN)
            # delta = sp_after - sp_before
            #
            # rewards[b] = sp_after + 100.0 * cs_after - 2.0 * n_gaps

            # ottimizza cs
            sp_after = _board_sp_score(tmp_parent)
            cs_after = _board_cs_score(tmp_parent)
            em_after = sum(
                1 for c in range(len(tmp_parent[0]))
                if (col := [tmp_parent[r][c] for r in range(len(tmp_parent))])[0] != GAP_TOKEN
                and all(x == col[0] for x in col)
            )
            n_gaps = sum(1 for row in tmp_parent for t in row if t == GAP_TOKEN)
            delta = sp_after - sp_before

            # Reward bilanciato sui tre obiettivi.
            # Scale: SP ~ [-300, +300], CS·400 ~ [0, +200], EM·20 ~ [0, +200], gap_pen ~ [-180, 0]
            rewards[b] = sp_after + 400.0 * cs_after + 20.0 * em_after - 1.0 * n_gaps
            deltas_per_pending[pending_idx].append(delta)
            sp_after_per_pending[pending_idx].append(sp_after)

            if delta > best_delta_per_pending[pending_idx]:
                best_delta_per_pending[pending_idx] = delta
                best_parent_per_pending[pending_idx] = tmp_parent

        # Commit ONLY improvements, ONLY the best of each group.
        n_committed = 0
        for pending_idx in range(n_pending):
            pid = self._pending_parents[pending_idx]
            best_parent = best_parent_per_pending[pending_idx]
            best_delta = best_delta_per_pending[pending_idx]
            if best_parent is not None and best_delta > 0:
                self.population[pid] = best_parent
                self._cached_scores[pid] = self._pending_sp_before[pending_idx] + best_delta
                self._picks_since_gain[pid] = 0
                n_committed += 1
            else:
                self._picks_since_gain[pid] += 1

        if self._step_count < 3:
            print(f"[DBG-POST] step={self._step_count} "
                  f"committed={n_committed} "
                  f"pop_mean={float(np.mean(self._cached_scores)):.1f} "
                  f"pop_max={float(np.max(self._cached_scores)):.1f}")

        # Periodic NSGA-II evolution.
        self._step_count += 1
        if self._step_count % self.evolve_freq == 0:
            self._evolve_population()

        flat_deltas = [d for ds in deltas_per_pending for d in ds]
        flat_sp = [s for ss in sp_after_per_pending for s in ss]
        n_flat = max(1, len(flat_deltas))

        metrics = {
            "population_gain_mean": float(np.mean(
                [c - b for c, b in zip(self._cached_scores, self._baseline_scores)])),
            "reseeds_per_step": float(self._n_reseeded),
            "delta_sp_mean": float(np.mean(flat_deltas)) if flat_deltas else 0.0,
            "delta_sp_max": float(np.max(flat_deltas)) if flat_deltas else 0.0,
            "delta_sp_min": float(np.min(flat_deltas)) if flat_deltas else 0.0,
            "sp_after_mean": float(np.mean(flat_sp)) if flat_sp else 0.0,
            "improvements_pct": float(
                sum(1 for d in flat_deltas if d > 0) / n_flat * 100.0
            ),
            "population_sp_mean": float(np.mean(self._cached_scores)),
            "population_sp_max": float(np.max(self._cached_scores)),
            "commits_per_step": float(n_committed),
        }

        return (
            torch.from_numpy(rewards).to(self.device).float(),
            metrics,
        )

    # ------------------------------------------------------------------ #
    def _evolve_population(self) -> None:
        N = len(self.population)
        keep = N // 2
        gain = [self._cached_scores[i] - self._baseline_scores[i] for i in range(N)]
        order = sorted(range(N), key=lambda i: -gain[i])
        new_pop = [self.population[i] for i in order[:keep]]
        new_scores = [self._cached_scores[i] for i in order[:keep]]
        new_base = [self._baseline_scores[i] for i in order[:keep]]
        new_stall = [self._picks_since_gain[i] for i in order[:keep]]

        while len(new_pop) < N:
            seed = self.rng.choice(self._seed_pool)
            new_pop.append([list(row) for row in seed])
            sp = _board_sp_score(new_pop[-1])
            new_scores.append(sp)
            new_base.append(sp)
            new_stall.append(0)

        self.population = new_pop
        self._cached_scores = new_scores
        self._baseline_scores = new_base
        self._picks_since_gain = new_stall

    def _crossover(
        self,
        a: list[list[int]],
        b: list[list[int]],
    ) -> list[list[int]]:
        L = max(max(len(r) for r in a), max(len(r) for r in b))
        cut = L // 2
        a_pad = [r + [GAP_TOKEN] * (L - len(r)) for r in a]
        b_pad = [r + [GAP_TOKEN] * (L - len(r)) for r in b]
        n_rows = min(len(a_pad), len(b_pad))
        child = []
        for r in range(n_rows):
            child.append(a_pad[r][:cut] + b_pad[r][cut:])
        return child