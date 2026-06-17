"""
Unit tests for nf_grpo.utils.scoring and NFGRPOEnvironment.

Key tests
---------
* `test_zero_vs_max_action_produce_different_reward` reproduces the
  exact regression you observed: with the original scoring, actions
  [0,0,...] and [5,5,...] gave identical rewards on three identical
  sequences. This test proves our fix distinguishes them.

* `test_correct_alignment_beats_degenerate_alignment` sanity-checks
  that a good alignment still receives a HIGHER reward than one with
  many useless all-gap columns, preventing an over-correction.

Run from project root:

    python -m unittest nf_grpo.tests.test_scoring -v
"""
from __future__ import annotations

import types
import unittest

import torch

from nf_grpo.utils.environment import NFGRPOEnvironment
from nf_grpo.utils.scoring import compute_cs_score, compute_sp_score


def make_fake_config(
    gap_token: int = 5,
    pad_token: int = 0,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        GAP_TOKEN=gap_token,
        PADDING_TOKEN=pad_token,
        MATCH_REWARD=4.0,
        MISMATCH_PENALTY=-4.0,
        GAP_PENALTY=-4.0,
        GAP_OPEN_PENALTY=-4.0,
        GAP_EXTEND_PENALTY=-1.0,
    )


# --------------------------------------------------------------------- #
# Group 1: compute_sp_score basic correctness                           #
# --------------------------------------------------------------------- #
class TestSPScoreBasic(unittest.TestCase):

    def test_identical_rows_fully_match(self):
        """Three identical rows, no gaps -> perfect score."""
        seqs = torch.tensor([
            [[1, 2, 3, 4],
             [1, 2, 3, 4],
             [1, 2, 3, 4]],
        ])
        score = compute_sp_score(
            seqs, gap_token=5, pad_token=0,
            match_reward=4.0, mismatch_penalty=-4.0,
            gap_open_penalty=-4.0,
        )
        # 3 pairs * 4 columns * 4 reward = 48
        self.assertAlmostEqual(score.item(), 48.0)

    def test_all_mismatch(self):
        """Three distinct rows, no gaps -> pure mismatch."""
        seqs = torch.tensor([
            [[1, 2, 3, 4],
             [2, 3, 4, 1],
             [3, 4, 1, 2]],
        ])
        score = compute_sp_score(
            seqs, gap_token=5, pad_token=0,
            match_reward=4.0, mismatch_penalty=-4.0,
            gap_open_penalty=-4.0,
        )
        # 3 pairs * 4 columns * -4 penalty = -48
        self.assertAlmostEqual(score.item(), -48.0)

    def test_output_is_per_batch(self):
        """Two batch items, should return a (B,) tensor."""
        seqs = torch.tensor([
            [[1, 2], [1, 2], [1, 2]],
            [[1, 2], [3, 4], [5, 5]],
        ])
        scores = compute_sp_score(
            seqs, gap_token=5, pad_token=0,
        )
        self.assertEqual(scores.shape, (2,))


# --------------------------------------------------------------------- #
# Group 2: THE REGRESSION TEST for the all-gap bug                      #
# --------------------------------------------------------------------- #
class TestAllGapColumnFix(unittest.TestCase):
    """
    These tests reproduce the bug the user observed empirically and
    confirm the fix resolves it without affecting good alignments.
    """

    def _aligned_identical_three_rows(self, length: int) -> torch.Tensor:
        """Three rows of length `length`, content [1,2,3,4,1,2,3,4,...]."""
        row = torch.tensor([(i % 4) + 1 for i in range(length)])
        return row.unsqueeze(0).repeat(3, 1).unsqueeze(0)  # (1, 3, L)

    def _make_max_gap_aligned(self, base_length: int) -> torch.Tensor:
        """
        Simulate the alignment produced by action=[5,5,...,5] on 3
        identical rows of `base_length` nucleotides.

        Each nucleotide is preceded by 5 gaps, so the total length is
        base_length * 6, and each row has the same pattern.
        """
        per_nuc = 6  # 5 gaps + 1 nucleotide
        out = torch.full(
            (1, 3, base_length * per_nuc), 5, dtype=torch.long
        )
        for r in range(3):
            for i in range(base_length):
                out[0, r, i * per_nuc + 5] = (i % 4) + 1
        return out

    def test_zero_vs_max_action_produce_different_reward(self):
        """
        REGRESSION TEST for the observed bug.

        Without the fix, action=zero and action=max-gaps produce the
        same reward on 3 identical rows. With the fix they must differ.
        """
        zero_aligned = self._aligned_identical_three_rows(length=4)
        max_aligned = self._make_max_gap_aligned(base_length=4)

        # Without fix: both should score +48 (the documented bug).
        score_zero_nofix = compute_sp_score(
            zero_aligned, gap_token=5, pad_token=0,
        ).item()
        score_max_nofix = compute_sp_score(
            max_aligned, gap_token=5, pad_token=0,
        ).item()
        self.assertAlmostEqual(score_zero_nofix, score_max_nofix)

        # With fix: the max-gap alignment must be STRICTLY worse.
        score_zero_fix = compute_sp_score(
            zero_aligned, gap_token=5, pad_token=0,
            all_gap_column_penalty=-4.0,
        ).item()
        score_max_fix = compute_sp_score(
            max_aligned, gap_token=5, pad_token=0,
            all_gap_column_penalty=-4.0,
        ).item()
        self.assertEqual(score_zero_fix, score_zero_nofix)  # no gaps -> unchanged
        self.assertLess(
            score_max_fix, score_zero_fix,
            f"Max-gap alignment must be penalized: "
            f"zero={score_zero_fix}, max={score_max_fix}"
        )

    def test_all_gap_column_count_is_correct(self):
        """
        Specifically verify we're counting exactly the all-gap columns.

        Manually built 3x6 alignment with 2 all-gap columns and
        4 normal columns of identical nucleotides.
        """
        seqs = torch.tensor([
            [[1, 5, 5, 2, 3, 4],
             [1, 5, 5, 2, 3, 4],
             [1, 5, 5, 2, 3, 4]],
        ])
        base = compute_sp_score(
            seqs, gap_token=5, pad_token=0, gap_open_penalty=-4.0,
        ).item()
        with_fix = compute_sp_score(
            seqs, gap_token=5, pad_token=0,
            gap_open_penalty=-4.0,
            all_gap_column_penalty=-10.0,
        ).item()
        # Difference must be exactly 2 all-gap columns * -10 = -20.
        self.assertAlmostEqual(with_fix - base, -20.0)

    def test_padding_only_columns_are_not_penalized(self):
        """
        A column of pure padding must NOT trigger the all-gap penalty,
        even though padding happens to not be the gap token. This
        guards against a common bug where batched sequences of
        different lengths create trailing padding-only columns.
        """
        # Two rows of shape (1, 3, 5); last column is padding-only.
        seqs = torch.tensor([
            [[1, 2, 3, 4, 0],
             [1, 2, 3, 4, 0],
             [1, 2, 3, 4, 0]],
        ])
        base = compute_sp_score(
            seqs, gap_token=5, pad_token=0, gap_open_penalty=-4.0,
        ).item()
        with_fix = compute_sp_score(
            seqs, gap_token=5, pad_token=0,
            gap_open_penalty=-4.0,
            all_gap_column_penalty=-100.0,  # large, visible if triggered
        ).item()
        self.assertAlmostEqual(base, with_fix)

    def test_fix_preserves_good_alignments(self):
        """
        A legitimate alignment with a single gap in one row should
        NOT be penalized by the all-gap fix (because no column has
        gaps across ALL rows).
        """
        # Row 1 has a single gap at column 2.
        seqs = torch.tensor([
            [[1, 2, 3, 4],
             [1, 2, 5, 4],   # one gap here
             [1, 2, 3, 4]],
        ])
        base = compute_sp_score(
            seqs, gap_token=5, pad_token=0,
            gap_open_penalty=-4.0,
        ).item()
        with_fix = compute_sp_score(
            seqs, gap_token=5, pad_token=0,
            gap_open_penalty=-4.0,
            all_gap_column_penalty=-100.0,
        ).item()
        self.assertAlmostEqual(base, with_fix)

    def test_disable_fix_reproduces_original_behavior(self):
        """all_gap_column_penalty=None returns original behavior."""
        max_aligned = self._make_max_gap_aligned(base_length=3)
        orig = compute_sp_score(
            max_aligned, gap_token=5, pad_token=0,
            all_gap_column_penalty=None,
        )
        zero_pen = compute_sp_score(
            max_aligned, gap_token=5, pad_token=0,
            all_gap_column_penalty=0.0,
        )
        self.assertAlmostEqual(orig.item(), zero_pen.item())


# --------------------------------------------------------------------- #
# Group 3: Affine gap behavior                                          #
# --------------------------------------------------------------------- #
class TestAffineGap(unittest.TestCase):

    def test_extend_cheaper_than_open(self):
        """
        A gap run of length 3 should cost gap_open + 2 * gap_extend,
        which is cheaper than 3 * gap_open.
        """
        # Row 0 has 3 consecutive gaps vs row 1 which has residues.
        seqs = torch.tensor([
            [[5, 5, 5, 1, 2],
             [1, 2, 3, 1, 2]],
        ])
        flat = compute_sp_score(
            seqs, gap_token=5, pad_token=0,
            gap_open_penalty=-4.0,
            gap_extend_penalty=None,
        ).item()
        affine = compute_sp_score(
            seqs, gap_token=5, pad_token=0,
            gap_open_penalty=-4.0,
            gap_extend_penalty=-1.0,
        ).item()
        # Affine should be higher (less negative): open once, extend twice.
        # Difference on the gap run: flat=-12, affine=-4+(-1)*2=-6, +6 delta.
        self.assertGreater(affine, flat)


# --------------------------------------------------------------------- #
# Group 4: CS score (unchanged from sibling module)                     #
# --------------------------------------------------------------------- #
class TestCSScore(unittest.TestCase):

    def test_all_identical_all_conserved(self):
        seqs = torch.tensor([
            [[1, 2, 3], [1, 2, 3], [1, 2, 3]],
        ])
        cs = compute_cs_score(seqs, gap_token=5, pad_token=0)
        self.assertAlmostEqual(cs.item(), 100.0, places=3)

    def test_column_with_gap_not_counted(self):
        seqs = torch.tensor([
            [[1, 5, 3], [1, 2, 3], [1, 2, 3]],
        ])
        cs = compute_cs_score(seqs, gap_token=5, pad_token=0)
        # Col 0 and 2 are conserved; col 1 has a gap -> 2/3.
        self.assertAlmostEqual(cs.item(), 2.0 / 3.0 * 100.0, places=3)


# --------------------------------------------------------------------- #
# Group 5: NFGRPOEnvironment end-to-end                                 #
# --------------------------------------------------------------------- #
class TestNFGRPOEnvironment(unittest.TestCase):

    def test_evaluate_batch_signature(self):
        cfg = make_fake_config()
        env = NFGRPOEnvironment(cfg, device="cpu", all_gap_column_penalty=-4.0)
        state = torch.tensor([
            [[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]],
        ])
        actions = torch.zeros_like(state)
        rewards, metrics = env.evaluate_batch(state, actions)
        self.assertEqual(tuple(rewards.shape), (1,))
        self.assertIn("SP", metrics)
        self.assertIn("CS", metrics)
        self.assertIn("AL", metrics)

    def test_zero_vs_max_action_now_differ(self):
        """
        The exact scenario from the user's console output:
        'ATCG ATCG ATCG' x3, compare actions zero/one/max.
        With the fixed environment, they must produce DIFFERENT rewards.
        """
        cfg = make_fake_config()
        env = NFGRPOEnvironment(cfg, device="cpu", all_gap_column_penalty=-4.0)
        state = torch.tensor([
            [[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
             [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
             [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]],
        ])
        r0, _ = env.evaluate_batch(state, torch.zeros_like(state))
        r1, _ = env.evaluate_batch(state, torch.ones_like(state))
        r5, _ = env.evaluate_batch(state, torch.full_like(state, 5))

        # Zero action is the reference (alignment is perfect, no penalty).
        # One action inserts 1 gap per position -> still same pattern on
        #   all rows but many new all-gap columns -> strictly worse.
        # Max action is even more spread out -> strictly worse still.
        self.assertGreater(r0.item(), r1.item())
        self.assertGreater(r1.item(), r5.item())

    def test_all_gap_penalty_disabled_matches_original(self):
        """
        With all_gap_column_penalty=0.0 the environment must reproduce
        the bug-ful original behavior: zero and max rewards equal.
        """
        cfg = make_fake_config()
        env = NFGRPOEnvironment(cfg, device="cpu", all_gap_column_penalty=0.0)
        state = torch.tensor([
            [[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
             [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
             [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]],
        ])
        r0, _ = env.evaluate_batch(state, torch.zeros_like(state))
        r5, _ = env.evaluate_batch(state, torch.full_like(state, 5))
        self.assertAlmostEqual(r0.item(), r5.item())


if __name__ == "__main__":
    unittest.main(verbosity=2)