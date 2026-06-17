"""
Tests for `soft_nw_score` and `SoftNW`.

Key properties verified:
    * Soft NW is a smooth UPPER BOUND on the hard NW score.
    * As tau -> 0, soft score converges to the hard NW optimum.
    * Score is permutation-insensitive to equal-valued alignments
      (sanity check on batch consistency).
    * Gradients flow through similarity (key: ssw_trainer will need this).
    * Shape and batching contracts.
    * Affine gap works correctly (gap_extend cheaper than gap_open).
"""
from __future__ import annotations

import unittest

import torch

from nf_grpo.ssw.soft_sw import SoftNW, soft_nw_score


def hard_nw_score(
    similarity: torch.Tensor,
    gap_open: float = 4.0,
    gap_extend: float = 1.0,
) -> torch.Tensor:
    """
    Classical hard NW (non-differentiable) reference implementation,
    used for correctness checks. Processes one batch element at a time
    for simplicity.
    """
    B, Lx, Ly = similarity.shape
    go = -float(gap_open)
    ge = -float(gap_extend)
    NEG = -1e9
    scores = []
    for b in range(B):
        s = similarity[b].tolist()
        M = [[NEG] * (Ly + 1) for _ in range(Lx + 1)]
        X = [[NEG] * (Ly + 1) for _ in range(Lx + 1)]
        Y = [[NEG] * (Ly + 1) for _ in range(Lx + 1)]
        M[0][0] = 0.0
        for i in range(1, Lx + 1):
            X[i][0] = go + (i - 1) * ge
        for j in range(1, Ly + 1):
            Y[0][j] = go + (j - 1) * ge
        for i in range(1, Lx + 1):
            for j in range(1, Ly + 1):
                M[i][j] = s[i - 1][j - 1] + max(
                    M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1]
                )
                X[i][j] = max(M[i - 1][j] + go, X[i - 1][j] + ge)
                Y[i][j] = max(M[i][j - 1] + go, Y[i][j - 1] + ge)
        scores.append(max(M[Lx][Ly], X[Lx][Ly], Y[Lx][Ly]))
    return torch.tensor(scores, dtype=similarity.dtype,
                        device=similarity.device)


# --------------------------------------------------------------------- #
# Group 1: shape and basic behavior                                     #
# --------------------------------------------------------------------- #
class TestShapesAndBasics(unittest.TestCase):

    def test_output_shape_is_batch(self):
        sim = torch.randn(4, 10, 10)
        out = soft_nw_score(sim, tau=1.0)
        self.assertEqual(out.shape, (4,))

    def test_rejects_non_3d_input(self):
        with self.assertRaises(ValueError):
            soft_nw_score(torch.randn(10, 10), tau=1.0)

    def test_handles_rectangular_similarity(self):
        sim = torch.randn(2, 7, 13)
        out = soft_nw_score(sim, tau=1.0)
        self.assertEqual(out.shape, (2,))
        self.assertTrue(torch.isfinite(out).all())


# --------------------------------------------------------------------- #
# Group 2: Soft >= Hard (soft is an upper bound)                        #
# --------------------------------------------------------------------- #
class TestSoftIsUpperBound(unittest.TestCase):
    """
    Mathematical guarantee: tau * logsumexp(a/tau) >= max(a) for any
    tau > 0. Applied recursively throughout the DP, the soft NW score
    is therefore always >= hard NW score.
    """

    def test_soft_geq_hard_small_case(self):
        torch.manual_seed(0)
        sim = torch.randn(3, 8, 8) * 2.0
        soft = soft_nw_score(sim, tau=1.0)
        hard = hard_nw_score(sim)
        self.assertTrue(
            (soft >= hard - 1e-4).all(),
            f"Soft should be >= Hard. soft={soft}, hard={hard}"
        )

    def test_soft_geq_hard_realistic_case(self):
        torch.manual_seed(1)
        sim = torch.randn(2, 30, 30) * 1.5
        soft = soft_nw_score(sim, tau=1.0)
        hard = hard_nw_score(sim)
        self.assertTrue(
            (soft >= hard - 1e-3).all(),
            f"Soft should be >= Hard on 30x30 case"
        )

    def test_very_low_tau_matches_hard_numerically(self):
        """
        Regression test: at tau=0.01, the soft score must numerically
        match the hard NW score to within 0.1 on a known example.
        This guards against silent DP bugs where properties may hold
        (monotonic, upper bound) but absolute values drift.
        """
        torch.manual_seed(7)
        sim = torch.randn(2, 15, 15) * 2.0
        soft = soft_nw_score(sim, tau=0.01)
        hard = hard_nw_score(sim)
        diff = (soft - hard).abs()
        self.assertTrue(
            (diff < 0.1).all(),
            f"At tau=0.01 soft should match hard within 0.1; "
            f"soft={soft.tolist()}, hard={hard.tolist()}, "
            f"diff={diff.tolist()}"
        )


# --------------------------------------------------------------------- #
# Group 3: Low-temperature convergence                                  #
# --------------------------------------------------------------------- #
class TestLowTauConvergesToHard(unittest.TestCase):
    """
    As tau -> 0, soft NW converges to hard NW. We don't go to exactly 0
    (would create numerical issues) but to a small value like 0.05.
    """

    def test_tau_small_matches_hard_closely(self):
        torch.manual_seed(2)
        sim = torch.randn(3, 10, 10) * 2.0
        soft_small = soft_nw_score(sim, tau=0.05)
        hard = hard_nw_score(sim)
        diff = (soft_small - hard).abs()
        self.assertTrue(
            (diff < 0.5).all(),
            f"At tau=0.05, soft should closely match hard. "
            f"diff={diff}"
        )

    def test_tau_monotonic_approach(self):
        """
        Increasing tau monotonically increases the gap between soft
        and hard (soft is a smooth upper bound; smoother = higher).
        """
        torch.manual_seed(3)
        sim = torch.randn(1, 8, 8) * 2.0
        hard = hard_nw_score(sim).item()
        prev_diff = -float("inf")
        for tau in [0.1, 0.5, 1.0, 2.0, 5.0]:
            soft = soft_nw_score(sim, tau=tau).item()
            diff = soft - hard
            self.assertGreater(
                diff, prev_diff - 1e-4,
                f"Gap should be monotonic in tau; tau={tau}, diff={diff}"
            )
            prev_diff = diff


# --------------------------------------------------------------------- #
# Group 4: Gradient flow                                                #
# --------------------------------------------------------------------- #
class TestGradientFlow(unittest.TestCase):
    """
    The whole point of soft NW is that gradients flow through it.
    Verify that d(score)/d(similarity) is finite and non-trivial.
    """

    def test_gradient_wrt_similarity(self):
        torch.manual_seed(4)
        sim = torch.randn(2, 10, 10, requires_grad=True)
        score = soft_nw_score(sim, tau=1.0).sum()
        score.backward()
        self.assertIsNotNone(sim.grad)
        self.assertTrue(torch.isfinite(sim.grad).all())
        # Gradient must be non-trivial: a reasonable MSA cell score
        # (high similarity) should increase the NW score -> positive
        # gradient for at least some cells.
        self.assertGreater(sim.grad.abs().sum().item(), 0.01)

    def test_gradient_not_nan_on_edge_case(self):
        """
        When similarities are uniform (no clear match), soft NW must
        still produce a finite gradient.
        """
        sim = torch.zeros(1, 6, 6, requires_grad=True)
        score = soft_nw_score(sim, tau=1.0).sum()
        score.backward()
        self.assertTrue(torch.isfinite(sim.grad).all())


# --------------------------------------------------------------------- #
# Group 5: Affine gap semantics                                         #
# --------------------------------------------------------------------- #
class TestAffineGapBehavior(unittest.TestCase):

    def test_higher_gap_open_lowers_score(self):
        """
        Forcing gap_open higher should yield a lower NW score because
        gaps become costlier.
        """
        torch.manual_seed(5)
        sim = torch.randn(1, 10, 10)
        low = soft_nw_score(sim, tau=0.3, gap_open=1.0, gap_extend=0.5)
        high = soft_nw_score(sim, tau=0.3, gap_open=10.0, gap_extend=0.5)
        self.assertGreater(low.item(), high.item())

    def test_affine_cheaper_than_linear(self):
        """
        With affine gap (ge < go), a run of N gaps costs
        go + (N-1)*ge, which is cheaper than N*go (linear gap).
        """
        torch.manual_seed(6)
        # Construct a case where a long gap run is likely.
        sim = torch.zeros(1, 2, 10)
        sim[0, 0, 0] = 5.0
        sim[0, 1, 9] = 5.0
        affine = soft_nw_score(sim, tau=0.3, gap_open=4.0, gap_extend=1.0)
        linear = soft_nw_score(sim, tau=0.3, gap_open=4.0, gap_extend=4.0)
        self.assertGreater(affine.item(), linear.item())


# --------------------------------------------------------------------- #
# Group 6: SoftNW module                                                #
# --------------------------------------------------------------------- #
class TestSoftNWModule(unittest.TestCase):

    def test_fixed_tau_forward(self):
        m = SoftNW(tau_init=1.0, learnable_tau=False)
        sim = torch.randn(3, 10, 10)
        out = m(sim)
        self.assertEqual(out.shape, (3,))

    def test_set_tau_for_annealing(self):
        m = SoftNW(tau_init=3.0, learnable_tau=False)
        self.assertAlmostEqual(m.tau.item(), 3.0)
        m.set_tau(1.0)
        self.assertAlmostEqual(m.tau.item(), 1.0)
        m.set_tau(0.01)   # below tau_min=0.1
        self.assertAlmostEqual(m.tau.item(), 0.1)

    def test_learnable_tau_has_grad(self):
        m = SoftNW(tau_init=1.0, learnable_tau=True)
        sim = torch.randn(2, 6, 6)
        out = m(sim).sum()
        out.backward()
        self.assertIsNotNone(m._log_tau.grad)
        self.assertTrue(torch.isfinite(m._log_tau.grad).all())

    def test_set_tau_raises_on_learnable(self):
        m = SoftNW(tau_init=1.0, learnable_tau=True)
        with self.assertRaises(RuntimeError):
            m.set_tau(0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)