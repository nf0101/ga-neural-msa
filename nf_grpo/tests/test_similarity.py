"""
Tests for `SimilarityModule`.

Verifies:
    * Output shape is (B, Lx, Ly) for arbitrary Lx != Ly.
    * Gradient flows back to input embeddings AND to projection weights.
    * Scale and bias are learnable (have grad after backward).
    * Orthogonal init on proj.weight produces a valid rotation-ish matrix.
    * Module plays well with soft_nw_score in a composed pipeline
      (this is the core contract — we need embeddings -> similarity ->
      NW score -> gradient reaches embeddings).
    * Bias/scale are applied as documented (sanity check formula).
"""
from __future__ import annotations

import math
import unittest

import torch

from nf_grpo.ssw.similarity import SimilarityModule
from nf_grpo.ssw.soft_sw import soft_nw_score


# --------------------------------------------------------------------- #
# Group 1: shapes and plumbing                                          #
# --------------------------------------------------------------------- #
class TestShapes(unittest.TestCase):

    def test_output_shape_matches_LxLy(self):
        sm = SimilarityModule(d_in=16, d_proj=16)
        emb_x = torch.randn(4, 7, 16)
        emb_y = torch.randn(4, 13, 16)
        out = sm(emb_x, emb_y)
        self.assertEqual(out.shape, (4, 7, 13))

    def test_square_case(self):
        sm = SimilarityModule(d_in=8, d_proj=8)
        emb_x = torch.randn(2, 5, 8)
        emb_y = torch.randn(2, 5, 8)
        out = sm(emb_x, emb_y)
        self.assertEqual(out.shape, (2, 5, 5))

    def test_d_proj_different_from_d_in(self):
        sm = SimilarityModule(d_in=32, d_proj=8)
        emb_x = torch.randn(1, 6, 32)
        emb_y = torch.randn(1, 6, 32)
        out = sm(emb_x, emb_y)
        self.assertEqual(out.shape, (1, 6, 6))

    def test_reject_wrong_d_in(self):
        sm = SimilarityModule(d_in=16)
        with self.assertRaises(ValueError):
            sm(torch.randn(1, 5, 8), torch.randn(1, 5, 16))

    def test_reject_wrong_batch(self):
        sm = SimilarityModule(d_in=16)
        with self.assertRaises(ValueError):
            sm(torch.randn(2, 5, 16), torch.randn(3, 5, 16))

    def test_reject_non_3d(self):
        sm = SimilarityModule(d_in=16)
        with self.assertRaises(ValueError):
            sm(torch.randn(5, 16), torch.randn(5, 16))


# --------------------------------------------------------------------- #
# Group 2: formula correctness                                          #
# --------------------------------------------------------------------- #
class TestFormula(unittest.TestCase):
    """
    Sanity-check the exact computation: sim = s * (px . py) / sqrt(d) + b.
    """

    def test_bias_additive(self):
        """Changing bias shifts the entire similarity by the same amount."""
        torch.manual_seed(0)
        sm1 = SimilarityModule(d_in=8, init_bias=0.0)
        sm2 = SimilarityModule(d_in=8, init_bias=3.0)
        # Force identical weights.
        sm2.proj.weight.data.copy_(sm1.proj.weight.data)
        sm2.scale.data.copy_(sm1.scale.data)

        emb = torch.randn(1, 4, 8)
        diff = sm2(emb, emb) - sm1(emb, emb)
        self.assertTrue(torch.allclose(
            diff, torch.full_like(diff, 3.0), atol=1e-5
        ))

    def test_scale_multiplicative(self):
        """Doubling scale doubles (sim - bias)."""
        torch.manual_seed(1)
        sm1 = SimilarityModule(d_in=8, init_scale=1.0, init_bias=0.0)
        sm2 = SimilarityModule(d_in=8, init_scale=2.0, init_bias=0.0)
        sm2.proj.weight.data.copy_(sm1.proj.weight.data)

        emb = torch.randn(1, 4, 8)
        out1 = sm1(emb, emb)
        out2 = sm2(emb, emb)
        self.assertTrue(torch.allclose(out2, 2.0 * out1, atol=1e-5))

    def test_scaled_dot_product_formula(self):
        """Verify exact (px . py) / sqrt(d_proj) computation."""
        torch.manual_seed(2)
        sm = SimilarityModule(d_in=4, d_proj=4,
                              init_scale=1.0, init_bias=0.0)

        emb = torch.randn(1, 3, 4)
        out = sm(emb, emb)

        # Reference compute.
        with torch.no_grad():
            px = sm.proj(emb)
            expected = (px @ px.transpose(-1, -2)) / math.sqrt(4)
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))


# --------------------------------------------------------------------- #
# Group 3: gradient flow                                                #
# --------------------------------------------------------------------- #
class TestGradients(unittest.TestCase):

    def test_grad_reaches_input_embeddings(self):
        sm = SimilarityModule(d_in=8)
        emb_x = torch.randn(2, 5, 8, requires_grad=True)
        emb_y = torch.randn(2, 5, 8, requires_grad=True)
        out = sm(emb_x, emb_y).sum()
        out.backward()
        self.assertIsNotNone(emb_x.grad)
        self.assertIsNotNone(emb_y.grad)
        self.assertGreater(emb_x.grad.abs().sum().item(), 1e-4)
        self.assertGreater(emb_y.grad.abs().sum().item(), 1e-4)

    def test_grad_reaches_projection(self):
        sm = SimilarityModule(d_in=8)
        emb_x = torch.randn(2, 5, 8)
        emb_y = torch.randn(2, 5, 8)
        out = sm(emb_x, emb_y).sum()
        out.backward()
        self.assertIsNotNone(sm.proj.weight.grad)
        self.assertGreater(sm.proj.weight.grad.abs().sum().item(), 1e-4)

    def test_grad_reaches_scale_and_bias(self):
        sm = SimilarityModule(d_in=8)
        emb_x = torch.randn(2, 5, 8)
        emb_y = torch.randn(2, 5, 8)
        out = sm(emb_x, emb_y).sum()
        out.backward()
        self.assertIsNotNone(sm.scale.grad)
        self.assertIsNotNone(sm.bias.grad)
        # Scale grad depends on content; bias grad = numel of output.
        expected_bias_grad = 2 * 5 * 5      # B * Lx * Ly
        self.assertAlmostEqual(
            sm.bias.grad.item(), float(expected_bias_grad), places=3
        )


# --------------------------------------------------------------------- #
# Group 4: end-to-end composition with soft_nw_score                    #
# --------------------------------------------------------------------- #
class TestComposedPipeline(unittest.TestCase):
    """
    The real contract: embeddings -> similarity -> NW score -> gradient
    must flow back to the embeddings. This is what the SSW trainer in
    B4 will rely on.
    """

    def test_gradient_flows_end_to_end(self):
        sm = SimilarityModule(d_in=16)
        emb_x = torch.randn(3, 10, 16, requires_grad=True)
        emb_y = torch.randn(3, 10, 16, requires_grad=True)

        sim = sm(emb_x, emb_y)
        score = soft_nw_score(sim, tau=1.0, gap_open=4.0, gap_extend=1.0)
        loss = -score.sum()              # maximize score == minimize -score
        loss.backward()

        self.assertIsNotNone(emb_x.grad)
        self.assertIsNotNone(emb_y.grad)
        self.assertTrue(torch.isfinite(emb_x.grad).all())
        self.assertTrue(torch.isfinite(emb_y.grad).all())
        self.assertGreater(emb_x.grad.abs().mean().item(), 1e-5)

    def test_higher_similarity_gives_higher_score(self):
        """
        When embeddings match perfectly at diagonal positions, the
        soft-NW score should be substantially higher than with random
        embeddings.
        """
        sm = SimilarityModule(d_in=16, init_scale=1.0, init_bias=0.0)

        # Identical embeddings: high diagonal similarity.
        torch.manual_seed(0)
        emb = torch.randn(1, 10, 16)
        sim_same = sm(emb, emb)
        score_same = soft_nw_score(
            sim_same, tau=0.3, gap_open=4.0, gap_extend=1.0
        ).item()

        # Uncorrelated embeddings.
        torch.manual_seed(100)
        emb_y = torch.randn(1, 10, 16)
        sim_diff = sm(emb, emb_y)
        score_diff = soft_nw_score(
            sim_diff, tau=0.3, gap_open=4.0, gap_extend=1.0
        ).item()

        self.assertGreater(
            score_same, score_diff,
            f"Matching embeddings should yield higher NW score: "
            f"same={score_same}, diff={score_diff}"
        )


# --------------------------------------------------------------------- #
# Group 5: orthogonal init                                              #
# --------------------------------------------------------------------- #
class TestOrthogonalInit(unittest.TestCase):

    def test_proj_weight_is_orthogonal_at_init(self):
        sm = SimilarityModule(d_in=16, d_proj=16)
        W = sm.proj.weight.detach()
        # W @ W.T should be approximately I for square orthogonal matrix.
        WWt = W @ W.T
        I = torch.eye(16)
        self.assertTrue(
            torch.allclose(WWt, I, atol=1e-5),
            f"Projection weight not orthogonal at init; "
            f"max|W@W.T - I| = {(WWt - I).abs().max().item()}"
        )

    def test_scale_and_bias_init_values(self):
        sm = SimilarityModule(d_in=8, init_scale=2.5, init_bias=-1.3)
        self.assertAlmostEqual(sm.scale.item(), 2.5, places=5)
        self.assertAlmostEqual(sm.bias.item(), -1.3, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)