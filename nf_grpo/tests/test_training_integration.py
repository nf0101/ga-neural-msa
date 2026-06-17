"""
Smoke integration tests for Step 5 artifacts.

We don't import `train_nf_grpo` as a module because it depends on
project-level `config.py` and `dataset_module` that exist only in the
user's real environment. Instead we:

    1. Unit-test `checkpointing` in isolation (round-trip of state).
    2. Reproduce the training loop body with synthetic data + FakeEnv
       to validate that the orchestration is correct.

Run:

    python -m unittest nf_grpo.tests.test_training_integration -v
"""
from __future__ import annotations

import copy
import tempfile
import types
import unittest
from pathlib import Path

import torch

from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.trainer.grpo_canonical import GRPOConfig, GRPOTrainerCanonical
from nf_grpo.utils.checkpointing import (
    CHECKPOINT_VERSION,
    load_training_checkpoint,
    save_training_checkpoint,
)


# --------------------------------------------------------------------- #
# Shared fixtures                                                       #
# --------------------------------------------------------------------- #
def make_fake_config(
    num_rows: int = 3,
    max_len: int = 20,
    vocab_size: int = 7,
    max_gaps: int = 5,
    padding_token: int = 0,
    gap_token: int = 5,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        AGENT_WINDOW_ROW=num_rows,
        AGENT_WINDOW_COLUMN=max_len,
        VOCAB_SIZE=vocab_size,
        MAX_GAPS_PER_POS=max_gaps,
        PADDING_TOKEN=padding_token,
        GAP_TOKEN=gap_token,
        NUCLEOTIDES_MAP={
            "P": padding_token, "A": 1, "T": 2, "C": 3, "G": 4,
            "-": gap_token, "N": 6,
        },
    )


def toy_reward_fn(state, actions):
    """Dense, learnable reward: sum of actions per rollout."""
    rewards = actions.float().sum(dim=(1, 2))
    return rewards, {"SP": rewards.mean().item(), "CS": 0.0,
                     "AL": float(state.shape[2]), "EM": 0.0}


# --------------------------------------------------------------------- #
# Group 1: checkpointing unit tests                                     #
# --------------------------------------------------------------------- #
class TestCheckpointRoundtrip(unittest.TestCase):

    def setUp(self):
        self.cfg = make_fake_config()
        self.grpo_cfg = GRPOConfig(
            group_size=4, grpo_epochs=1, ref_update_freq=1000,
        )

    def _build_fresh_trainer(self):
        agent = build_grpo_agent(
            self.cfg, device="cpu", n_layers=1, dropout=0.0,
        )
        trainer = GRPOTrainerCanonical(
            agent, toy_reward_fn, config=self.grpo_cfg,
        )
        return agent, trainer

    def test_save_writes_file(self):
        agent, trainer = self._build_fresh_trainer()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt.pt"
            save_training_checkpoint(
                path,
                agent=agent, ref_policy=trainer.ref_policy,
                step_count=0, epoch=0, grpo_config=self.grpo_cfg,
            )
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 0)

    def test_roundtrip_preserves_actor_weights(self):
        agent1, trainer1 = self._build_fresh_trainer()
        # Give the actor some non-trivial weights by training a step.
        state = torch.randint(1, 7, (2, 3, 8))
        trainer1.train_step(state)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt.pt"
            save_training_checkpoint(
                path,
                agent=agent1, ref_policy=trainer1.ref_policy,
                step_count=1, epoch=1, grpo_config=self.grpo_cfg,
            )

            # Build a fresh trainer with random weights.
            agent2, trainer2 = self._build_fresh_trainer()
            # Verify they start DIFFERENT.
            self.assertFalse(torch.allclose(
                next(agent1.actor.parameters()),
                next(agent2.actor.parameters()),
                atol=1e-6,
            ))

            meta = load_training_checkpoint(
                path,
                agent=agent2, ref_policy=trainer2.ref_policy,
                grpo_config=self.grpo_cfg,
            )
            self.assertEqual(meta["step_count"], 1)
            self.assertEqual(meta["epoch"], 1)

            # After load, all parameters must match.
            for p1, p2 in zip(
                agent1.actor.parameters(), agent2.actor.parameters()
            ):
                self.assertTrue(torch.allclose(p1, p2, atol=1e-6))

    def test_roundtrip_preserves_optimizer_state(self):
        agent1, trainer1 = self._build_fresh_trainer()
        # Train a few steps so Adam accumulates non-trivial moments.
        for _ in range(3):
            state = torch.randint(1, 7, (2, 3, 8))
            trainer1.train_step(state)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt.pt"
            save_training_checkpoint(
                path,
                agent=agent1, ref_policy=trainer1.ref_policy,
                step_count=3, epoch=1, grpo_config=self.grpo_cfg,
            )

            agent2, trainer2 = self._build_fresh_trainer()
            load_training_checkpoint(
                path,
                agent=agent2, ref_policy=trainer2.ref_policy,
                grpo_config=self.grpo_cfg,
            )

            # Compare one of Adam's exp_avg buffers across optimizers.
            state1 = agent1.optimizer.state_dict()["state"]
            state2 = agent2.optimizer.state_dict()["state"]
            self.assertEqual(set(state1.keys()), set(state2.keys()))
            for k in state1:
                if "exp_avg" in state1[k]:
                    self.assertTrue(torch.allclose(
                        state1[k]["exp_avg"],
                        state2[k]["exp_avg"],
                        atol=1e-6,
                    ))

    def test_roundtrip_preserves_reference_policy(self):
        agent1, trainer1 = self._build_fresh_trainer()
        # Force an update so ref and actor differ.
        state = torch.randint(1, 7, (2, 3, 8))
        trainer1.train_step(state)

        # Snapshot the ref policy output BEFORE save.
        x = torch.randint(0, 7, (1, 3, 6))
        mask = x != 0
        actions = torch.zeros_like(x)
        lp_before = trainer1.ref_policy.log_prob(x, actions, mask=mask).clone()

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt.pt"
            save_training_checkpoint(
                path,
                agent=agent1, ref_policy=trainer1.ref_policy,
                step_count=1, epoch=1, grpo_config=self.grpo_cfg,
            )

            agent2, trainer2 = self._build_fresh_trainer()
            load_training_checkpoint(
                path,
                agent=agent2, ref_policy=trainer2.ref_policy,
                grpo_config=self.grpo_cfg,
            )

            lp_after = trainer2.ref_policy.log_prob(x, actions, mask=mask)
            self.assertTrue(torch.allclose(lp_before, lp_after, atol=1e-6))

    def test_resume_refs_stays_frozen(self):
        """After load, ref params must still have requires_grad=False."""
        agent1, trainer1 = self._build_fresh_trainer()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt.pt"
            save_training_checkpoint(
                path,
                agent=agent1, ref_policy=trainer1.ref_policy,
                step_count=0, epoch=0, grpo_config=self.grpo_cfg,
            )
            agent2, trainer2 = self._build_fresh_trainer()
            load_training_checkpoint(
                path,
                agent=agent2, ref_policy=trainer2.ref_policy,
                grpo_config=self.grpo_cfg,
            )
            for p in trainer2.ref_policy.ref_actor.parameters():
                self.assertFalse(p.requires_grad)


# --------------------------------------------------------------------- #
# Group 2: config compatibility guard                                   #
# --------------------------------------------------------------------- #
class TestConfigGuard(unittest.TestCase):

    def test_strict_load_rejects_algorithmic_mismatch(self):
        cfg = make_fake_config()
        grpo_cfg = GRPOConfig(group_size=4, grpo_epochs=1)
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        trainer = GRPOTrainerCanonical(agent, toy_reward_fn, config=grpo_cfg)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt.pt"
            save_training_checkpoint(
                path,
                agent=agent, ref_policy=trainer.ref_policy,
                step_count=0, epoch=0, grpo_config=grpo_cfg,
            )

            # Try to load with a DIFFERENT algorithmic setting.
            incompatible = GRPOConfig(group_size=8, grpo_epochs=1)
            agent2 = build_grpo_agent(
                cfg, device="cpu", n_layers=1, dropout=0.0
            )
            trainer2 = GRPOTrainerCanonical(
                agent2, toy_reward_fn, config=incompatible
            )
            with self.assertRaises(ValueError):
                load_training_checkpoint(
                    path,
                    agent=agent2, ref_policy=trainer2.ref_policy,
                    grpo_config=incompatible,
                )

    def test_tunable_field_mismatch_is_allowed(self):
        """Changing grad_clip_norm between runs must NOT block resume."""
        cfg = make_fake_config()
        old = GRPOConfig(group_size=4, grpo_epochs=1, grad_clip_norm=1.0)
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        trainer = GRPOTrainerCanonical(agent, toy_reward_fn, config=old)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt.pt"
            save_training_checkpoint(
                path,
                agent=agent, ref_policy=trainer.ref_policy,
                step_count=0, epoch=0, grpo_config=old,
            )

            new = GRPOConfig(group_size=4, grpo_epochs=1, grad_clip_norm=0.5)
            agent2 = build_grpo_agent(
                cfg, device="cpu", n_layers=1, dropout=0.0
            )
            trainer2 = GRPOTrainerCanonical(agent2, toy_reward_fn, config=new)
            # Should succeed.
            load_training_checkpoint(
                path,
                agent=agent2, ref_policy=trainer2.ref_policy,
                grpo_config=new,
            )

    def test_version_mismatch_raises(self):
        """Checkpoints from a future format must fail with a clear error."""
        cfg = make_fake_config()
        grpo_cfg = GRPOConfig(group_size=4, grpo_epochs=1)
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        trainer = GRPOTrainerCanonical(agent, toy_reward_fn, config=grpo_cfg)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ckpt.pt"
            save_training_checkpoint(
                path,
                agent=agent, ref_policy=trainer.ref_policy,
                step_count=0, epoch=0, grpo_config=grpo_cfg,
            )

            # Tamper with the version field.
            tampered = torch.load(path, weights_only=False)
            tampered["version"] = "999.0"
            torch.save(tampered, path)

            agent2 = build_grpo_agent(
                cfg, device="cpu", n_layers=1, dropout=0.0
            )
            trainer2 = GRPOTrainerCanonical(
                agent2, toy_reward_fn, config=grpo_cfg
            )
            with self.assertRaises(RuntimeError):
                load_training_checkpoint(
                    path,
                    agent=agent2, ref_policy=trainer2.ref_policy,
                    grpo_config=grpo_cfg,
                )


# --------------------------------------------------------------------- #
# Group 3: end-to-end mini training + resume                            #
# --------------------------------------------------------------------- #
class TestEndToEndTrainingLoop(unittest.TestCase):
    """
    Mimics the inner body of train_nf_grpo.py with synthetic data.
    Verifies that:
      (a) a few epochs run without errors;
      (b) the reward signal moves in the expected direction;
      (c) saving and resuming yields identical subsequent behavior.
    """

    def test_mini_training_produces_learning(self):
        torch.manual_seed(0)
        cfg = make_fake_config()
        agent = build_grpo_agent(
            cfg, device="cpu", n_layers=1, dropout=0.0, lr=5e-3,
        )
        trainer = GRPOTrainerCanonical(
            agent, toy_reward_fn,
            config=GRPOConfig(
                group_size=4, grpo_epochs=2,
                kl_coef=0.0, ref_update_freq=10_000,
            ),
        )

        def avg_action():
            state = torch.randint(1, 7, (8, 3, 10))
            with torch.no_grad():
                mask = agent.build_mask(state)
                dist = agent.actor.get_distribution(state, mask=mask)
                return dist.sample().float().mean().item()

        before = avg_action()
        for _ in range(20):
            state = torch.randint(1, 7, (4, 3, 10))
            trainer.train_step(state)
        after = avg_action()
        self.assertGreater(
            after, before + 0.1,
            f"Training loop failed to shift policy: "
            f"before={before:.3f}, after={after:.3f}"
        )

    def test_resume_with_rng_is_bitwise_continuation(self):
        """
        When save_rng_state=True (default) and restore_rng=True, a
        resumed training run must produce bit-identical subsequent
        parameters compared to an uninterrupted run.

        Sequence A: train 5 steps straight.
        Sequence B: train 2, save (with RNG), load on fresh trainer
                    (restore RNG), train 3 more.
        """
        torch.manual_seed(42)
        cfg = make_fake_config()
        grpo_cfg = GRPOConfig(
            group_size=4, grpo_epochs=1,
            kl_coef=0.0, ref_update_freq=10_000,
        )

        # Deterministic batches (driven from a separate RNG so that
        # batch creation does not depend on training-time sampling).
        batch_rng = torch.Generator().manual_seed(1)
        batches = [
            torch.randint(1, 7, (3, 3, 8), generator=batch_rng)
            for _ in range(5)
        ]

        # --- Run A: 5 consecutive steps ---
        torch.manual_seed(100)
        agent_a = build_grpo_agent(
            cfg, device="cpu", n_layers=1, dropout=0.0
        )
        trainer_a = GRPOTrainerCanonical(
            agent_a, toy_reward_fn, config=grpo_cfg
        )
        for b in batches:
            trainer_a.train_step(b)
        final_a = [p.detach().clone() for p in agent_a.actor.parameters()]

        # --- Run B: 2 steps -> save -> fresh load -> 3 steps ---
        torch.manual_seed(100)
        agent_b = build_grpo_agent(
            cfg, device="cpu", n_layers=1, dropout=0.0
        )
        trainer_b = GRPOTrainerCanonical(
            agent_b, toy_reward_fn, config=grpo_cfg
        )
        for b in batches[:2]:
            trainer_b.train_step(b)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mid.pt"
            save_training_checkpoint(
                path,
                agent=agent_b, ref_policy=trainer_b.ref_policy,
                step_count=2, epoch=0, grpo_config=grpo_cfg,
                save_rng_state=True,
            )

            agent_c = build_grpo_agent(
                cfg, device="cpu", n_layers=1, dropout=0.0
            )
            trainer_c = GRPOTrainerCanonical(
                agent_c, toy_reward_fn, config=grpo_cfg
            )
            load_training_checkpoint(
                path,
                agent=agent_c, ref_policy=trainer_c.ref_policy,
                grpo_config=grpo_cfg,
                restore_rng=True,
            )
            trainer_c._step_count = 2
            for b in batches[2:]:
                trainer_c.train_step(b)
            final_c = [p.detach().clone() for p in agent_c.actor.parameters()]

        for pa, pc in zip(final_a, final_c):
            diff = (pa - pc).abs().max().item()
            self.assertLess(
                diff, 1e-5,
                f"Bit-identical resume failed: max_diff={diff}"
            )

    def test_resume_without_rng_continues_training(self):
        """
        When save_rng_state=False or restore_rng=False, the resumed run
        will diverge numerically from any other trajectory due to fresh
        sampling. The key guarantee is that training CONTINUES: the
        post-resume parameters must be different from the checkpoint
        they were loaded from (otherwise resume is silently broken).
        """
        torch.manual_seed(0)
        cfg = make_fake_config()
        grpo_cfg = GRPOConfig(
            group_size=4, grpo_epochs=1,
            kl_coef=0.0, ref_update_freq=10_000,
        )
        batch_rng = torch.Generator().manual_seed(1)
        batches = [
            torch.randint(1, 7, (3, 3, 8), generator=batch_rng)
            for _ in range(5)
        ]

        # Train 2 steps, snapshot weights at save time, save without RNG.
        agent = build_grpo_agent(
            cfg, device="cpu", n_layers=1, dropout=0.0
        )
        trainer = GRPOTrainerCanonical(
            agent, toy_reward_fn, config=grpo_cfg
        )
        for b in batches[:2]:
            trainer.train_step(b)
        at_save = [p.detach().clone() for p in agent.actor.parameters()]

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mid.pt"
            save_training_checkpoint(
                path,
                agent=agent, ref_policy=trainer.ref_policy,
                step_count=2, epoch=0, grpo_config=grpo_cfg,
                save_rng_state=False,
            )

            # Load into fresh trainer, continue training 3 steps.
            agent_c = build_grpo_agent(
                cfg, device="cpu", n_layers=1, dropout=0.0
            )
            trainer_c = GRPOTrainerCanonical(
                agent_c, toy_reward_fn, config=grpo_cfg
            )
            load_training_checkpoint(
                path,
                agent=agent_c, ref_policy=trainer_c.ref_policy,
                grpo_config=grpo_cfg, restore_rng=False,
            )
            # After load, parameters must equal at-save snapshot.
            for p_ref, p_now in zip(at_save, agent_c.actor.parameters()):
                self.assertTrue(torch.allclose(p_ref, p_now, atol=1e-6))

            # Now train more.
            trainer_c._step_count = 2
            for b in batches[2:]:
                trainer_c.train_step(b)

            # After additional training, parameters must DIFFER from
            # the at-save snapshot (i.e., training continued).
            max_diff = max(
                (p_ref - p_now).abs().max().item()
                for p_ref, p_now
                in zip(at_save, agent_c.actor.parameters())
            )
            self.assertGreater(
                max_diff, 1e-5,
                "After resume+train, parameters unchanged -- "
                "resume may have silently skipped optimizer state."
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)