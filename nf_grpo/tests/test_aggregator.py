"""
Tests for `MSAPairwiseAggregator`.

Covers:
    * Shape correctness: (B, R, L, d) -> (B,) SP score.
    * Pair enumeration is C(R, 2) in canonical order.
    * Gradient flows end-to-end from MSA embeddings to the loss.
    * Sum is exactly the sum of pairwise scores (sanity check).
    * SP score is permutation-invariant under row reshuffling (ordering
      of rows shouldn't matter for all-pairs aggregation).
    * Works for arbitrary R (3 and 6 at minimum).
    * Training a single step actually REDUCES loss (end-to-end learnability).
"""
from __future__ import annotations

import unittest

import torch

from nf_grpo.ssw.aggregator import MSAPairwiseAggregator


# --------------------------------------------------------------------- #
# Group 1: shapes and pair enumeration                                  #
# --------------------------------------------------------------------- #
class TestShapesAndPairs(unittest.TestCase):

    def test_output_shape_batch_only(self):
        agg = MSAPairwiseAggregator(d_in=16)
        emb = torch.randn(4, 3, 10, 16)
        out = agg(emb)
        self.assertEqual(out.shape, (4,))

    def test_pair_enumeration_R3(self):
        pairs = MSAPairwiseAggregator.enumerate_pairs(3)
        self.assertEqual(pairs, [(0, 1), (0, 2), (1, 2)])

    def test_pair_enumeration_R6(self):
        pairs = MSAPairwiseAggregator.enumerate_pairs(6)
        # C(6, 2) = 15 pairs
        self.assertEqual(len(pairs), 15)
        # Canonical order: increasing i, then increasing j > i
        self.assertEqual(pairs[0], (0, 1))
        self.assertEqual(pairs[-1], (4, 5))

    def test_return_pairwise(self):
        agg = MSAPairwiseAggregator(d_in=16)
        emb = torch.randn(2, 3, 8, 16)
        sp, pairwise = agg(emb, return_pairwise=True)
        self.assertEqual(sp.shape, (2,))
        self.assertEqual(pairwise.shape, (2, 3))      # 3 pairs for R=3

    def test_sum_equals_pairwise_sum(self):
        """SP score must be EXACTLY the sum of per-pair scores."""
        agg = MSAPairwiseAggregator(d_in=8)
        emb = torch.randn(3, 3, 6, 8)
        sp, pairwise = agg(emb, return_pairwise=True)
        torch.testing.assert_close(sp, pairwise.sum(dim=1))

    def test_R_greater_than_3(self):
        """Works for R=6 (15 pairs)."""
        agg = MSAPairwiseAggregator(d_in=8)
        emb = torch.randn(2, 6, 10, 8)
        sp, pairwise = agg(emb, return_pairwise=True)
        self.assertEqual(sp.shape, (2,))
        self.assertEqual(pairwise.shape, (2, 15))

    def test_rejects_non_4d(self):
        agg = MSAPairwiseAggregator(d_in=8)
        with self.assertRaises(ValueError):
            agg(torch.randn(3, 10, 8))      # missing R dim

    def test_rejects_R_lt_2(self):
        agg = MSAPairwiseAggregator(d_in=8)
        with self.assertRaises(ValueError):
            agg(torch.randn(2, 1, 10, 8))


# --------------------------------------------------------------------- #
# Group 2: permutation invariance                                       #
# --------------------------------------------------------------------- #
class TestPermutationInvariance(unittest.TestCase):
    """
    SP score over all pairs is invariant to the order of rows: summing
    (0,1) + (0,2) + (1,2) equals (1,0) + (2,0) + (2,1). If we shuffle
    the rows of the input, the output SP should stay the same
    (up to floating-point error).
    """

    def test_row_permutation_preserves_sp_score(self):
        torch.manual_seed(0)
        agg = MSAPairwiseAggregator(d_in=16)
        emb = torch.randn(2, 3, 10, 16)

        # Compute with original row ordering.
        sp_orig = agg(emb)

        # Shuffle rows: [2, 0, 1]
        emb_perm = emb[:, [2, 0, 1]]
        sp_perm = agg(emb_perm)

        torch.testing.assert_close(sp_orig, sp_perm, atol=1e-4, rtol=0)


# --------------------------------------------------------------------- #
# Group 3: gradient flow                                                #
# --------------------------------------------------------------------- #
class TestGradientFlow(unittest.TestCase):

    def test_grad_reaches_embeddings(self):
        agg = MSAPairwiseAggregator(d_in=16)
        emb = torch.randn(2, 3, 10, 16, requires_grad=True)
        loss = -agg(emb).sum()
        loss.backward()
        self.assertIsNotNone(emb.grad)
        self.assertTrue(torch.isfinite(emb.grad).all())
        self.assertGreater(emb.grad.abs().sum().item(), 1e-4)

    def test_grad_reaches_similarity_params(self):
        agg = MSAPairwiseAggregator(d_in=16)
        emb = torch.randn(2, 3, 10, 16)
        loss = -agg(emb).sum()
        loss.backward()

        # All parameters inside the shared SimilarityModule should
        # receive gradient from every pair computation.
        for name, p in agg.similarity.named_parameters():
            self.assertIsNotNone(p.grad, f"{name} has no grad")
            self.assertTrue(
                torch.isfinite(p.grad).all(),
                f"{name} has non-finite grad"
            )


# --------------------------------------------------------------------- #
# Group 4: end-to-end learnability                                      #
# --------------------------------------------------------------------- #
class TestEndToEndLearnability(unittest.TestCase):
    """
    The real contract: when we optimize on a synthetic task, the SP
    score increases. This confirms the entire pipeline (backbone-like
    embeddings -> similarity -> soft NW -> sum) is differentiable and
    useful for learning.
    """

    def test_one_step_increases_score(self):
        torch.manual_seed(42)
        # Start from random embeddings and treat them as trainable
        # parameters, simulating the backbone's output.
        emb = torch.randn(2, 3, 10, 16, requires_grad=True)
        agg = MSAPairwiseAggregator(d_in=16, d_proj=16)

        optim = torch.optim.Adam([emb] + list(agg.parameters()), lr=1e-2)

        initial_score = agg(emb, tau=1.0).mean().item()
        for _ in range(30):
            optim.zero_grad()
            loss = -agg(emb, tau=1.0).mean()
            loss.backward()
            optim.step()
        final_score = agg(emb, tau=1.0).mean().item()

        self.assertGreater(
            final_score, initial_score,
            f"SP score did not increase after optimization: "
            f"{initial_score} -> {final_score}"
        )

    def test_tau_annealing_in_forward(self):
        """Pass different tau values at forward time — no error, scores
        differ."""
        agg = MSAPairwiseAggregator(d_in=8)
        emb = torch.randn(1, 3, 8, 8)
        s_high = agg(emb, tau=3.0).item()
        s_low = agg(emb, tau=0.3).item()
        # Higher tau = higher SP score (smoother logsumexp).
        self.assertGreaterEqual(s_high, s_low - 1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)