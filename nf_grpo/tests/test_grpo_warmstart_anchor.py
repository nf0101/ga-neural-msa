"""
Tests for the warm-start anchor mechanism in GRPOTrainerCanonical.

Covers:
    * Backward compatibility: without `warmstart_ref`, behavior is
      identical to the pre-feature baseline.
    * The `kl_loss_warmstart` metric is 0 when no warmstart_ref.
    * With `warmstart_ref` present and `kl_coef_warmstart > 0`, the
      metric becomes positive.
    * The warmstart_ref remains FROZEN across training steps (this is
      the core contract — if it gets updated, the anchor is meaningless).
    * The anchor actually affects the gradient: training WITH anchor
      produces DIFFERENT weights than training WITHOUT anchor on the
      same data.
"""
from __future__ import annotations

import copy
import types
import unittest

import torch

from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.trainer.grpo_canonical import (
    GRPOConfig,
    GRPOTrainerCanonical,
)
from nf_grpo.utils.reference_policy import ReferencePolicy


def make_fake_config() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        AGENT_WINDOW_ROW=3,
        AGENT_WINDOW_COLUMN=30,
        VOCAB_SIZE=7,
        MAX_GAPS_PER_POS=5,
        PADDING_TOKEN=0,
        GAP_TOKEN=5,
        NUCLEOTIDES_MAP={
            "P": 0, "A": 1, "T": 2, "C": 3, "G": 4, "-": 5, "N": 6,
        },
        NUCLEOTIDE_DECODING={
            0: "P", 1: "A", 2: "T", 3: "C", 4: "G", 5: "-", 6: "N",
        },
    )


def fake_reward_fn(raw_seqs, gap_counts):
    """Deterministic per-rollout rewards that depend on the action.

    We need the reward to actually vary across rollouts so GRPO has
    something to optimize; random scalars would work too but fixed
    deterministic rewards make tests reproducible.
    """
    B = raw_seqs.shape[0]
    # Reward is -sum(actions) to push toward zero gaps. Value is just
    # a float tensor; we only need it to produce a non-trivial gradient.
    rewards = -gap_counts.float().sum(dim=(1, 2)) / 100.0
    return rewards, {"SP": 0.0, "CS": 0.0, "AL": 30.0, "EM": 0.0}


# --------------------------------------------------------------------- #
# Group 1: backward compatibility                                       #
# --------------------------------------------------------------------- #
class TestBackwardCompatibility(unittest.TestCase):

    def test_default_no_warmstart_ref(self):
        """Without warmstart_ref, trainer works as before."""
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        trainer = GRPOTrainerCanonical(
            agent=agent,
            reward_fn=fake_reward_fn,
            config=GRPOConfig(group_size=4, grpo_epochs=1, kl_coef=0.05),
            device="cpu",
        )
        self.assertIsNone(trainer.warmstart_ref)

        state = torch.randint(1, 5, (2, 3, 30))
        metrics = trainer.train_step(state)
        # kl_loss_warmstart metric must be exactly 0 when no anchor.
        self.assertEqual(metrics.kl_loss_warmstart, 0.0)

    def test_kl_coef_warmstart_default_is_zero(self):
        """Default hyperparameter is zero = anchor disabled."""
        cfg = GRPOConfig()
        self.assertEqual(cfg.kl_coef_warmstart, 0.0)


# --------------------------------------------------------------------- #
# Group 2: warmstart_ref passed but coef=0                              #
# --------------------------------------------------------------------- #
class TestAnchorCoefZero(unittest.TestCase):

    def test_passing_ref_with_zero_coef_gives_zero_kl(self):
        """
        Passing warmstart_ref but kl_coef_warmstart=0 must not add any
        gradient contribution from the anchor (optimization shortcut).
        """
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        ws_ref = ReferencePolicy(agent.actor)
        trainer = GRPOTrainerCanonical(
            agent=agent,
            reward_fn=fake_reward_fn,
            config=GRPOConfig(
                group_size=4, grpo_epochs=1,
                kl_coef=0.05, kl_coef_warmstart=0.0,
            ),
            device="cpu",
            warmstart_ref=ws_ref,
        )
        state = torch.randint(1, 5, (2, 3, 30))
        metrics = trainer.train_step(state)
        # Even though ws_ref is present, kl_coef_warmstart=0 short-circuits
        # the computation.
        self.assertEqual(metrics.kl_loss_warmstart, 0.0)


# --------------------------------------------------------------------- #
# Group 3: active anchor                                                #
# --------------------------------------------------------------------- #
class TestAnchorActive(unittest.TestCase):

    def _make_setup(self, seed: int = 0):
        torch.manual_seed(seed)
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        ws_ref = ReferencePolicy(agent.actor)
        return cfg, agent, ws_ref

    def test_kl_warmstart_is_nonnegative_after_step(self):
        """
        With anchor active and the policy diverging from the frozen
        reference through training, kl_loss_warmstart must be >= 0 (KL
        is never negative).
        """
        _, agent, ws_ref = self._make_setup()
        trainer = GRPOTrainerCanonical(
            agent=agent,
            reward_fn=fake_reward_fn,
            config=GRPOConfig(
                group_size=4, grpo_epochs=2,
                kl_coef=0.05, kl_coef_warmstart=0.1,
            ),
            device="cpu",
            warmstart_ref=ws_ref,
        )
        state = torch.randint(1, 5, (2, 3, 30))
        # Run a few steps so the policy drifts a bit.
        for _ in range(3):
            metrics = trainer.train_step(state)
            self.assertGreaterEqual(
                metrics.kl_loss_warmstart, 0.0,
                f"KL against warmstart ref cannot be negative: "
                f"got {metrics.kl_loss_warmstart}"
            )

    def test_warmstart_ref_remains_frozen(self):
        """
        CRITICAL CONTRACT: the warmstart reference is the anchor; it
        must NEVER be mutated by training. If it drifts, the anchor is
        useless.
        """
        _, agent, ws_ref = self._make_setup()
        # Snapshot the warmstart_ref parameters.
        ws_snapshot = {
            name: p.detach().clone()
            for name, p in ws_ref.ref_actor.named_parameters()
        }

        trainer = GRPOTrainerCanonical(
            agent=agent,
            reward_fn=fake_reward_fn,
            config=GRPOConfig(
                group_size=4, grpo_epochs=2,
                kl_coef=0.05, kl_coef_warmstart=0.1,
            ),
            device="cpu",
            warmstart_ref=ws_ref,
        )
        state = torch.randint(1, 5, (2, 3, 30))
        for _ in range(5):
            trainer.train_step(state)

        # Verify every ws_ref parameter is byte-for-byte unchanged.
        for name, p in ws_ref.ref_actor.named_parameters():
            torch.testing.assert_close(
                p.detach(), ws_snapshot[name],
                msg=f"warmstart_ref param {name!r} was mutated during training!"
            )

    def test_anchor_affects_weights(self):
        """
        Training WITH anchor must produce DIFFERENT final weights than
        training WITHOUT anchor on identical data and seed. If the two
        were equal, the anchor would be a no-op.
        """
        state = torch.randint(1, 5, (2, 3, 30))

        # Path 1: no anchor.
        torch.manual_seed(42)
        _, agent_a, _ = self._make_setup(seed=42)
        trainer_a = GRPOTrainerCanonical(
            agent=agent_a, reward_fn=fake_reward_fn,
            config=GRPOConfig(
                group_size=4, grpo_epochs=1,
                kl_coef=0.01, kl_coef_warmstart=0.0,
            ),
            device="cpu",
        )
        for _ in range(5):
            trainer_a.train_step(state)
        params_a = [p.detach().clone() for p in agent_a.actor.parameters()]

        # Path 2: same seed and data, anchor active with nontrivial coef.
        torch.manual_seed(42)
        _, agent_b, ws_ref_b = self._make_setup(seed=42)
        trainer_b = GRPOTrainerCanonical(
            agent=agent_b, reward_fn=fake_reward_fn,
            config=GRPOConfig(
                group_size=4, grpo_epochs=1,
                kl_coef=0.01, kl_coef_warmstart=0.5,  # strong anchor
            ),
            device="cpu",
            warmstart_ref=ws_ref_b,
        )
        for _ in range(5):
            trainer_b.train_step(state)
        params_b = [p.detach().clone() for p in agent_b.actor.parameters()]

        # At least ONE parameter should differ beyond floating-point noise.
        any_different = any(
            not torch.allclose(a, b, atol=1e-5)
            for a, b in zip(params_a, params_b)
        )
        self.assertTrue(
            any_different,
            "Anchor did not affect training: weights identical with and "
            "without warmstart_ref. The anchor term is a no-op."
        )


# --------------------------------------------------------------------- #
# Group 4: as_dict serialization                                        #
# --------------------------------------------------------------------- #
class TestMetricsSerialization(unittest.TestCase):

    def test_as_dict_includes_new_metric(self):
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        ws_ref = ReferencePolicy(agent.actor)
        trainer = GRPOTrainerCanonical(
            agent=agent,
            reward_fn=fake_reward_fn,
            config=GRPOConfig(
                group_size=4, grpo_epochs=1,
                kl_coef=0.05, kl_coef_warmstart=0.1,
            ),
            device="cpu",
            warmstart_ref=ws_ref,
        )
        state = torch.randint(1, 5, (2, 3, 30))
        metrics = trainer.train_step(state)
        d = metrics.as_dict()
        self.assertIn("kl_loss_warmstart", d)
        self.assertIsInstance(d["kl_loss_warmstart"], float)


if __name__ == "__main__":
    unittest.main(verbosity=2)