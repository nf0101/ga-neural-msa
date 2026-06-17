"""
Unit tests for CategoricalGapAdapter.

Run from the project root (the directory that contains both
`nf_grpo/` and `ppo_grpo/`):

    python -m unittest nf_grpo.tests.test_categorical -v

Or, if you have pytest installed:

    pytest nf_grpo/tests/test_categorical.py -v
"""
import unittest

import torch

from nf_grpo.agent.output_adapter.categorical import CategoricalGapAdapter
from ppo_grpo.agent.interfaces import IMSAOutputAdapter


class TestCategoricalGapAdapterBasics(unittest.TestCase):
    """Contract-level tests: interface compliance and construction."""

    def test_is_subclass_of_interface(self):
        self.assertTrue(issubclass(CategoricalGapAdapter, IMSAOutputAdapter))

    def test_logit_dim_matches_contract_example(self):
        adapter = CategoricalGapAdapter(max_gaps=5)
        self.assertEqual(adapter.logit_dim, 6)

    def test_logit_dim_edge_values(self):
        self.assertEqual(CategoricalGapAdapter(max_gaps=1).logit_dim, 2)
        self.assertEqual(CategoricalGapAdapter(max_gaps=10).logit_dim, 11)

    def test_invalid_max_gaps_rejected(self):
        with self.assertRaises(ValueError):
            CategoricalGapAdapter(max_gaps=0)
        with self.assertRaises(ValueError):
            CategoricalGapAdapter(max_gaps=-3)
        with self.assertRaises(ValueError):
            CategoricalGapAdapter(max_gaps=2.5)  # type: ignore[arg-type]


class TestLogitsToDist(unittest.TestCase):
    """Distribution construction, shapes, and sampling."""

    def setUp(self):
        self.max_gaps = 5
        self.adapter = CategoricalGapAdapter(self.max_gaps)
        torch.manual_seed(0)
        self.logits = torch.randn(2, 3, 4, self.adapter.logit_dim)

    def test_returns_categorical_distribution(self):
        dist = self.adapter.logits_to_dist(self.logits)
        self.assertIsInstance(dist, torch.distributions.Categorical)

    def test_batch_shape_preserves_board_structure(self):
        dist = self.adapter.logits_to_dist(self.logits)
        self.assertEqual(tuple(dist.batch_shape), (2, 3, 4))

    def test_sample_shape_and_range(self):
        dist = self.adapter.logits_to_dist(self.logits)
        actions = dist.sample()
        self.assertEqual(tuple(actions.shape), (2, 3, 4))
        self.assertTrue(actions.dtype == torch.long
                        or actions.dtype == torch.int64)
        self.assertGreaterEqual(actions.min().item(), 0)
        self.assertLessEqual(actions.max().item(), self.max_gaps)

    def test_log_prob_shape_matches_actions(self):
        dist = self.adapter.logits_to_dist(self.logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        self.assertEqual(log_probs.shape, actions.shape)
        self.assertTrue(torch.isfinite(log_probs).all())

    def test_log_prob_is_non_positive(self):
        dist = self.adapter.logits_to_dist(self.logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        self.assertTrue((log_probs <= 1e-5).all())

    def test_rejects_wrong_last_dim(self):
        bad_logits = torch.randn(2, 3, 4, self.adapter.logit_dim + 1)
        with self.assertRaises(ValueError):
            self.adapter.logits_to_dist(bad_logits)

    def test_rejects_wrong_rank(self):
        bad_logits = torch.randn(3, 4, self.adapter.logit_dim)
        with self.assertRaises(ValueError):
            self.adapter.logits_to_dist(bad_logits)


class TestMasking(unittest.TestCase):
    """Padding mask must collapse the distribution to a Dirac on class 0."""

    def setUp(self):
        self.max_gaps = 3
        self.adapter = CategoricalGapAdapter(self.max_gaps)
        torch.manual_seed(42)
        self.B, self.R, self.L = 2, 2, 5
        self.logits = torch.randn(
            self.B, self.R, self.L, self.adapter.logit_dim
        )
        self.mask = torch.ones(self.B, self.R, self.L, dtype=torch.bool)
        self.mask[0, 0, 3] = False
        self.mask[0, 0, 4] = False
        self.mask[1, 1, 4] = False

    def test_sampling_on_padding_is_always_zero(self):
        dist = self.adapter.logits_to_dist(self.logits, self.mask)
        for _ in range(50):
            actions = dist.sample()
            padding_actions = actions[~self.mask]
            self.assertTrue(
                (padding_actions == 0).all(),
                f"Found non-zero action on padding: {padding_actions}"
            )

    def test_log_prob_of_zero_on_padding_is_near_zero(self):
        dist = self.adapter.logits_to_dist(self.logits, self.mask)
        zero_actions = torch.zeros(
            self.B, self.R, self.L, dtype=torch.long
        )
        log_probs = dist.log_prob(zero_actions)
        padding_logprobs = log_probs[~self.mask]
        self.assertTrue(
            torch.allclose(
                padding_logprobs,
                torch.zeros_like(padding_logprobs),
                atol=1e-4,
            ),
            f"Expected ~0, got {padding_logprobs}"
        )

    def test_log_prob_of_nonzero_on_padding_is_very_negative(self):
        dist = self.adapter.logits_to_dist(self.logits, self.mask)
        forbidden_actions = torch.ones(
            self.B, self.R, self.L, dtype=torch.long
        )
        log_probs = dist.log_prob(forbidden_actions)
        padding_logprobs = log_probs[~self.mask]
        self.assertTrue(
            (padding_logprobs < -1e6).all(),
            f"Expected very negative, got {padding_logprobs}"
        )

    def test_valid_positions_untouched_by_mask(self):
        dist_unmasked = self.adapter.logits_to_dist(self.logits)
        dist_masked = self.adapter.logits_to_dist(self.logits, self.mask)
        probs_u = dist_unmasked.probs
        probs_m = dist_masked.probs
        valid_probs_u = probs_u[self.mask]
        valid_probs_m = probs_m[self.mask]
        self.assertTrue(
            torch.allclose(valid_probs_u, valid_probs_m, atol=1e-6),
            "Mask altered probabilities on valid positions"
        )

    def test_mask_shape_mismatch_raises(self):
        bad_mask = torch.ones(self.B, self.R, self.L + 1, dtype=torch.bool)
        with self.assertRaises(ValueError):
            self.adapter.logits_to_dist(self.logits, bad_mask)

    def test_mask_does_not_mutate_input_logits(self):
        original = self.logits.clone()
        _ = self.adapter.logits_to_dist(self.logits, self.mask)
        self.assertTrue(torch.equal(self.logits, original))


class TestDecode(unittest.TestCase):
    """decode must produce the nested-list format consumed by Environment."""

    def setUp(self):
        self.adapter = CategoricalGapAdapter(max_gaps=5)

    def test_decode_shape_and_types(self):
        actions = torch.tensor(
            [[[0, 1, 2, 3], [4, 5, 0, 1]], [[2, 3, 4, 5], [1, 0, 1, 2]]],
            dtype=torch.long,
        )
        decoded = self.adapter.decode(actions)
        self.assertIsInstance(decoded, list)
        self.assertEqual(len(decoded), 2)
        self.assertEqual(len(decoded[0]), 2)
        self.assertEqual(len(decoded[0][0]), 4)
        self.assertTrue(all(
            isinstance(v, int)
            for batch in decoded for row in batch for v in row
        ))

    def test_decode_values_preserved(self):
        actions = torch.tensor([[[0, 3, 5]]], dtype=torch.long)
        decoded = self.adapter.decode(actions)
        self.assertEqual(decoded, [[[0, 3, 5]]])

    def test_decode_accepts_float_actions_by_casting(self):
        actions = torch.tensor([[[0.0, 2.0, 4.0]]])
        decoded = self.adapter.decode(actions)
        self.assertEqual(decoded, [[[0, 2, 4]]])

    def test_decode_rejects_wrong_rank(self):
        bad = torch.zeros(3, 4, dtype=torch.long)
        with self.assertRaises(ValueError):
            self.adapter.decode(bad)

    def test_decode_detaches_from_graph(self):
        x = torch.tensor([[[0, 1, 2]]], dtype=torch.long, requires_grad=False)
        decoded = self.adapter.decode(x)
        self.assertNotIsInstance(decoded[0][0][0], torch.Tensor)


class TestGradientFlow(unittest.TestCase):
    """log_prob must be differentiable w.r.t. logits (GRPO prerequisite)."""

    def test_log_prob_backward_produces_finite_grads(self):
        adapter = CategoricalGapAdapter(max_gaps=4)
        logits = torch.randn(1, 2, 3, adapter.logit_dim, requires_grad=True)
        dist = adapter.logits_to_dist(logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        loss = -log_probs.sum()
        loss.backward()

        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_gradient_with_mask_only_on_valid_positions(self):
        adapter = CategoricalGapAdapter(max_gaps=3)
        logits = torch.randn(1, 1, 4, adapter.logit_dim, requires_grad=True)
        mask = torch.tensor([[[True, True, False, False]]])
        dist = adapter.logits_to_dist(logits, mask)
        actions = torch.zeros(1, 1, 4, dtype=torch.long)
        log_probs = dist.log_prob(actions)
        log_probs.sum().backward()

        grad_on_padding = logits.grad[0, 0, 2:]
        self.assertTrue(
            grad_on_padding.abs().max().item() < 1e-3,
            f"Gradient leaked on padding: max={grad_on_padding.abs().max()}"
        )


class TestConsistencyWithGRPOLoop(unittest.TestCase):
    """
    Mini end-to-end sanity check that mirrors a GRPO training step:
    sample -> log_prob_old -> re-evaluate under current policy -> ratio.
    """

    def test_ratio_of_same_policy_is_one(self):
        """If the policy has not changed, pi_new / pi_old must be exactly 1."""
        adapter = CategoricalGapAdapter(max_gaps=4)
        logits = torch.randn(2, 3, 5, adapter.logit_dim)
        mask = torch.ones(2, 3, 5, dtype=torch.bool)

        dist_old = adapter.logits_to_dist(logits, mask)
        actions = dist_old.sample()
        log_probs_old = dist_old.log_prob(actions)

        dist_new = adapter.logits_to_dist(logits, mask)
        log_probs_new = dist_new.log_prob(actions)

        ratio = torch.exp(log_probs_new - log_probs_old)
        self.assertTrue(
            torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5),
            f"Expected ratio == 1, got mean={ratio.mean()}, "
            f"max_dev={(ratio - 1.0).abs().max()}"
        )

    def test_ratio_changes_when_logits_shift(self):
        """Sanity: if we perturb the logits, the ratio must deviate from 1."""
        adapter = CategoricalGapAdapter(max_gaps=4)
        torch.manual_seed(123)
        logits_old = torch.randn(1, 2, 4, adapter.logit_dim)
        dist_old = adapter.logits_to_dist(logits_old)
        actions = dist_old.sample()
        log_probs_old = dist_old.log_prob(actions)

        logits_new = logits_old + 0.5 * torch.randn_like(logits_old)
        dist_new = adapter.logits_to_dist(logits_new)
        log_probs_new = dist_new.log_prob(actions)

        ratio = torch.exp(log_probs_new - log_probs_old)
        self.assertFalse(
            torch.allclose(ratio, torch.ones_like(ratio), atol=1e-3),
            "Ratio did not move under logit perturbation"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)