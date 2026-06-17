"""
Integration test for the warm-start → GRPO handoff.

Verifies:
    1. The actor can be trained with SupervisedWarmStartTrainer without
       breaking compatibility with GRPOTrainerCanonical.
    2. Weights DO change after the supervised phase (trainer has effect).
    3. GRPO trainer can be built and trained on an actor that just went
       through supervised training — no state corruption, no NaNs.
"""
from __future__ import annotations

import types
import unittest

import torch

from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.trainer.grpo_canonical import GRPOConfig, GRPOTrainerCanonical
from nf_grpo.trainer.supervised_warmstart import (
    SupervisedConfig,
    SupervisedWarmStartTrainer,
)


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
        MATCH_REWARD=4.0,
        MISMATCH_PENALTY=-4.0,
        GAP_PENALTY=-4.0,
        GAP_OPEN_PENALTY=-4.0,
        GAP_EXTEND_PENALTY=-1.0,
    )


def snapshot_params(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def params_differ(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return any(
        not torch.allclose(p_a, p_b, atol=1e-6)
        for p_a, p_b in zip(a, b)
    )


class TestSupervisedToGRPOHandoff(unittest.TestCase):

    def test_supervised_changes_actor_weights(self):
        """After SupervisedWarmStartTrainer, actor weights must change."""
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        trainer = SupervisedWarmStartTrainer(
            agent,
            config=SupervisedConfig(lr=1e-2, label_smoothing=0.1),
            device="cpu",
        )

        before = snapshot_params(agent.actor)
        state = torch.randint(1, 5, (4, 3, 30))
        target = torch.randint(0, 6, (4, 3, 30))
        for _ in range(5):
            trainer.train_step(state, target)
        after = snapshot_params(agent.actor)

        self.assertTrue(
            params_differ(before, after),
            "Actor params should change after supervised training"
        )

    def test_grpo_trainer_works_on_warmstarted_actor(self):
        """
        After supervised training, GRPOTrainerCanonical must be able to
        construct and run on the same actor without errors.
        """
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)

        # Supervised phase.
        sup_trainer = SupervisedWarmStartTrainer(
            agent,
            config=SupervisedConfig(lr=1e-3),
            device="cpu",
        )
        state_sup = torch.randint(1, 5, (4, 3, 30))
        target_sup = torch.randint(0, 6, (4, 3, 30))
        for _ in range(3):
            sup_trainer.train_step(state_sup, target_sup)

        # Fake reward function (GRPO needs something callable).
        def fake_reward_fn(raw_seqs, gap_counts):
            B = raw_seqs.shape[0]
            rewards = torch.randn(B)
            return rewards, {"SP": 0.0, "CS": 0.0, "AL": 30.0, "EM": 0.0}

        # GRPO phase: must construct and run one train_step.
        # Reset the agent's optimizer with the desired GRPO learning
        # rate (this also wipes the CE-phase AdamW momentum).
        agent.optimizer = torch.optim.Adam(
            agent.actor.parameters(), lr=1e-4
        )
        grpo_trainer = GRPOTrainerCanonical(
            agent=agent,
            reward_fn=fake_reward_fn,
            config=GRPOConfig(
                group_size=4, grpo_epochs=1,
                clip_eps=0.2, kl_coef=0.05,
                entropy_coef=0.001, ref_update_freq=100,
                grad_clip_norm=1.0,
            ),
            device="cpu",
        )

        metrics = grpo_trainer.train_step(state_sup)
        # No NaN/Inf anywhere.
        from dataclasses import asdict
        for k, v in asdict(metrics).items():
            if isinstance(v, (int, float)):
                self.assertFalse(
                    torch.isnan(torch.tensor(float(v))).item(),
                    f"Metric {k} is NaN after GRPO train_step on "
                    f"warmstarted actor"
                )

    def test_actor_state_dict_compat(self):
        """
        Saving the actor after supervised, loading back, must produce
        identical forward outputs. This ensures checkpoint handoff
        between phases is robust.
        """
        cfg = make_fake_config()
        agent_a = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        sup = SupervisedWarmStartTrainer(agent_a, device="cpu")
        state = torch.randint(1, 5, (2, 3, 30))
        target = torch.randint(0, 6, (2, 3, 30))
        for _ in range(3):
            sup.train_step(state, target)

        # Save, rebuild, load.
        state_dict = agent_a.actor.state_dict()
        agent_b = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        agent_b.actor.load_state_dict(state_dict)

        # Both actors must produce the same distribution on the same
        # state.
        with torch.no_grad():
            mask = agent_a.build_mask(state)
            dist_a = agent_a.actor.get_distribution(state, mask)
            dist_b = agent_b.actor.get_distribution(state, mask)
            torch.testing.assert_close(dist_a.logits, dist_b.logits)


if __name__ == "__main__":
    unittest.main(verbosity=2)