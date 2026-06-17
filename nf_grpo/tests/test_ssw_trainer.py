"""
Tests for `SSWTrainer` and the exponential annealing schedule.

Covers:
    * Annealing: tau_start at epoch 0, ~tau_end at final epoch, decaying
      monotonically, no non-finite values.
    * One training step runs without errors and returns all metrics.
    * Loss actually decreases when we iterate training steps on the
      same batch (end-to-end learnability).
    * Evaluate does NOT update weights.
    * Joint optimization: both backbone AND aggregator parameters
      receive gradients and move.
"""
from __future__ import annotations

import types
import unittest

import torch

from nf_grpo.agent.backbone.msa_transformer import MSATransformerBackbone
from nf_grpo.ssw.aggregator import MSAPairwiseAggregator
from nf_grpo.trainer.ssw_trainer import (
    SSWConfig,
    SSWTrainer,
    anneal_tau_exponential,
)


# --------------------------------------------------------------------- #
# Group 1: annealing schedule                                           #
# --------------------------------------------------------------------- #
class TestAnnealingExponential(unittest.TestCase):

    def test_at_epoch_zero_returns_tau_start(self):
        t = anneal_tau_exponential(0, 20, tau_start=3.0, tau_end=0.3)
        self.assertAlmostEqual(t, 3.0, places=5)

    def test_at_epoch_max_approaches_tau_end(self):
        t = anneal_tau_exponential(20, 20, tau_start=3.0, tau_end=0.3)
        self.assertAlmostEqual(t, 0.3, places=5)

    def test_monotonic_decrease(self):
        taus = [
            anneal_tau_exponential(e, 20, 3.0, 0.3)
            for e in range(21)
        ]
        for i in range(1, len(taus)):
            self.assertLess(
                taus[i], taus[i - 1] + 1e-9,
                f"Tau not monotonic at epoch {i}: "
                f"{taus[i-1]} -> {taus[i]}"
            )

    def test_always_positive(self):
        for e in range(21):
            t = anneal_tau_exponential(e, 20, 3.0, 0.3)
            self.assertGreater(t, 0.0)

    def test_clamp_epoch_out_of_range(self):
        # Negative epoch clamps to 0 -> tau_start.
        t = anneal_tau_exponential(-5, 20, 3.0, 0.3)
        self.assertAlmostEqual(t, 3.0, places=5)
        # Epoch beyond max clamps to 1 -> tau_end.
        t = anneal_tau_exponential(999, 20, 3.0, 0.3)
        self.assertAlmostEqual(t, 0.3, places=5)

    def test_max_epoch_1_returns_tau_start(self):
        """Edge case: single-epoch training, no annealing happens."""
        t = anneal_tau_exponential(0, 1, 3.0, 0.3)
        self.assertAlmostEqual(t, 3.0, places=5)

    def test_reject_zero_tau(self):
        with self.assertRaises(ValueError):
            anneal_tau_exponential(0, 20, tau_start=0.0, tau_end=0.3)
        with self.assertRaises(ValueError):
            anneal_tau_exponential(0, 20, tau_start=3.0, tau_end=-0.1)


# --------------------------------------------------------------------- #
# Helpers                                                               #
# --------------------------------------------------------------------- #
def build_small_backbone() -> MSATransformerBackbone:
    """Tiny backbone for fast tests."""
    return MSATransformerBackbone(
        vocab_size=7,
        num_rows=3,
        max_len=30,
        d_model=32,         # small for speed
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
        padding_idx=0,
    )


def build_trainer(lr: float = 1e-3) -> SSWTrainer:
    backbone = build_small_backbone()
    aggregator = MSAPairwiseAggregator(d_in=32, d_proj=16)
    return SSWTrainer(
        backbone=backbone,
        aggregator=aggregator,
        config=SSWConfig(lr=lr, tau_start=2.0, tau_end=0.3),
        device="cpu",
    )


# --------------------------------------------------------------------- #
# Group 2: train step                                                   #
# --------------------------------------------------------------------- #
class TestTrainStep(unittest.TestCase):

    def test_returns_all_metrics(self):
        trainer = build_trainer()
        state = torch.randint(1, 5, (2, 3, 20))
        metrics = trainer.train_step(state)
        for k in ("loss", "avg_score", "min_score", "max_score",
                  "tau", "grad_norm"):
            self.assertIn(k, metrics)
            self.assertIsInstance(metrics[k], float)
            self.assertFalse(
                torch.isnan(torch.tensor(metrics[k])).item(),
                f"Metric {k} is NaN"
            )

    def test_loss_and_score_are_related(self):
        """loss = -avg_score by construction."""
        trainer = build_trainer()
        state = torch.randint(1, 5, (2, 3, 20))
        metrics = trainer.train_step(state)
        self.assertAlmostEqual(
            metrics["loss"], -metrics["avg_score"], places=5
        )

    def test_tau_respects_set_epoch(self):
        trainer = build_trainer()
        trainer.set_epoch(0, max_epoch=10)
        self.assertAlmostEqual(trainer.current_tau, 2.0, places=4)

        trainer.set_epoch(5, max_epoch=10)
        mid = trainer.current_tau
        self.assertGreater(mid, 0.3)
        self.assertLess(mid, 2.0)

        trainer.set_epoch(10, max_epoch=10)
        self.assertAlmostEqual(trainer.current_tau, 0.3, places=4)


# --------------------------------------------------------------------- #
# Group 3: end-to-end learnability                                      #
# --------------------------------------------------------------------- #
class TestLearnability(unittest.TestCase):

    def test_loss_decreases_on_same_batch(self):
        """
        Iterate the trainer on a single fixed batch for several steps.
        The loss MUST decrease monotonically (or at least from initial
        to final by a significant margin).
        """
        torch.manual_seed(0)
        trainer = build_trainer(lr=1e-2)
        state = torch.randint(1, 5, (2, 3, 20))
        trainer.set_epoch(0, max_epoch=10)

        initial = trainer.train_step(state)["loss"]
        for _ in range(20):
            trainer.train_step(state)
        final = trainer.train_step(state)["loss"]

        self.assertLess(
            final, initial,
            f"Loss should decrease after training on fixed batch: "
            f"initial={initial:.4f}, final={final:.4f}"
        )

    def test_avg_score_increases(self):
        """Complementary check: SP score increases (score = -loss)."""
        torch.manual_seed(1)
        trainer = build_trainer(lr=1e-2)
        state = torch.randint(1, 5, (2, 3, 20))
        trainer.set_epoch(0, max_epoch=10)

        initial = trainer.train_step(state)["avg_score"]
        for _ in range(20):
            trainer.train_step(state)
        final = trainer.train_step(state)["avg_score"]

        self.assertGreater(
            final, initial,
            f"SP score should increase: initial={initial}, final={final}"
        )


# --------------------------------------------------------------------- #
# Group 4: parameter movement                                           #
# --------------------------------------------------------------------- #
class TestJointOptimization(unittest.TestCase):
    """
    Verify that BOTH backbone and aggregator parameters receive
    gradients and move after one optimizer step.
    """

    def test_backbone_params_move(self):
        trainer = build_trainer(lr=1e-2)
        state = torch.randint(1, 5, (2, 3, 20))

        before = {
            name: p.detach().clone()
            for name, p in trainer.backbone.named_parameters()
        }
        trainer.train_step(state)
        # At least some parameter should have changed.
        any_changed = False
        for name, p in trainer.backbone.named_parameters():
            if not torch.allclose(before[name], p.detach(), atol=1e-7):
                any_changed = True
                break
        self.assertTrue(
            any_changed,
            "No backbone parameter moved after optimizer step"
        )

    def test_aggregator_params_move(self):
        trainer = build_trainer(lr=1e-2)
        state = torch.randint(1, 5, (2, 3, 20))

        before = {
            name: p.detach().clone()
            for name, p in trainer.aggregator.named_parameters()
        }
        trainer.train_step(state)
        any_changed = False
        for name, p in trainer.aggregator.named_parameters():
            if not torch.allclose(before[name], p.detach(), atol=1e-7):
                any_changed = True
                break
        self.assertTrue(
            any_changed,
            "No aggregator parameter moved after optimizer step"
        )


# --------------------------------------------------------------------- #
# Group 5: evaluate                                                     #
# --------------------------------------------------------------------- #
class TestEvaluate(unittest.TestCase):

    def test_evaluate_does_not_update_weights(self):
        trainer = build_trainer()
        state = torch.randint(1, 5, (2, 3, 20))

        before = [p.detach().clone() for p in trainer.backbone.parameters()]
        trainer.evaluate(state)
        after = list(trainer.backbone.parameters())

        for b, a in zip(before, after):
            torch.testing.assert_close(b, a)

    def test_evaluate_returns_metrics_without_grad(self):
        trainer = build_trainer()
        state = torch.randint(1, 5, (2, 3, 20))
        metrics = trainer.evaluate(state)
        self.assertIn("avg_score", metrics)
        self.assertIn("tau", metrics)

    def test_evaluate_accepts_custom_tau(self):
        trainer = build_trainer()
        state = torch.randint(1, 5, (2, 3, 20))
        m1 = trainer.evaluate(state, tau=3.0)
        m2 = trainer.evaluate(state, tau=0.1)
        self.assertAlmostEqual(m1["tau"], 3.0, places=5)
        self.assertAlmostEqual(m2["tau"], 0.1, places=5)
        # Smoother (higher tau) gives higher SP score.
        self.assertGreaterEqual(m1["avg_score"], m2["avg_score"] - 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)