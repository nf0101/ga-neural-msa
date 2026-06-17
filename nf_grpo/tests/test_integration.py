"""
End-to-end integration tests for the nf_grpo pipeline.

These tests exercise the full stack a real training loop would use:

    raw data (list of lists)
      -> IntegerStatePreprocessor (ppo_grpo)
         -> GRPO_Agent.get_action (ppo_grpo)
            -> MSA_Actor (ppo_grpo)
               -> MSATransformerBackbone (nf_grpo)
               -> CategoricalGapAdapter (nf_grpo)

No training happens here. We only validate that the assembled pipeline
produces well-formed actions with the correct shape, dtype, and range.

Run from project root:

    python -m unittest nf_grpo.tests.test_integration -v
"""
import types
import unittest

import torch

from ppo_grpo.agent.grpo_agent import GRPO_Agent
from ppo_grpo.data.integer import IntegerStatePreprocessor

from nf_grpo.agent.actor.categorical_actor import CategoricalMSA_Actor
from nf_grpo.agent.factory import build_grpo_agent


def make_fake_config(
    num_rows: int = 3,
    max_len: int = 30,
    vocab_size: int = 7,
    max_gaps: int = 5,
    padding_token: int = 0,
    gap_token: int = 5,
) -> types.SimpleNamespace:
    """
    Build a minimal stand-in for the real `config` module.

    We use SimpleNamespace instead of importing the project config to keep
    the test hermetic. The real config exposes many more fields unrelated
    to the pipeline under test.
    """
    return types.SimpleNamespace(
        AGENT_WINDOW_ROW=num_rows,
        AGENT_WINDOW_COLUMN=max_len,
        VOCAB_SIZE=vocab_size,
        MAX_GAPS_PER_POS=max_gaps,
        PADDING_TOKEN=padding_token,
        GAP_TOKEN=gap_token,
        NUCLEOTIDES_MAP={
            "P": padding_token,
            "A": 1, "T": 2, "C": 3, "G": 4,
            "-": gap_token,
            "N": 6,
        },
    )


# --------------------------------------------------------------------- #
# Test Group 1: Factory builds a correct GRPO_Agent                     #
# --------------------------------------------------------------------- #
class TestFactory(unittest.TestCase):

    def test_factory_returns_grpo_agent(self):
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu")
        self.assertIsInstance(agent, GRPO_Agent)
        # Verify the Categorical-aware actor subclass is used.
        self.assertIsInstance(agent.actor, CategoricalMSA_Actor)

    def test_factory_defaults_to_config_values(self):
        cfg = make_fake_config(num_rows=4, max_len=40, max_gaps=6)
        agent = build_grpo_agent(cfg, device="cpu")
        # Probe the backbone to verify it picked up config values.
        backbone = agent.actor.backbone
        self.assertEqual(backbone.num_rows, 4)
        # max_len is buffered (+16), so we check >= 40.
        self.assertGreaterEqual(backbone.max_len, 40)
        # Adapter max_gaps
        self.assertEqual(agent.actor.adapter.max_gaps, 6)

    def test_factory_overrides_take_precedence(self):
        cfg = make_fake_config(num_rows=3, max_len=30)
        agent = build_grpo_agent(
            cfg, device="cpu",
            num_rows=5, max_len=50,
            d_model=64, n_layers=1,
        )
        self.assertEqual(agent.actor.backbone.num_rows, 5)
        self.assertGreaterEqual(agent.actor.backbone.max_len, 50)
        self.assertEqual(agent.actor.backbone.output_dim, 64)
        self.assertEqual(len(agent.actor.backbone.layers), 1)

    def test_factory_agent_has_optimizer(self):
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", lr=5e-5)
        self.assertIsNotNone(agent.optimizer)
        # Peek at optimizer state to verify lr propagated.
        self.assertEqual(agent.optimizer.param_groups[0]["lr"], 5e-5)

    def test_factory_places_agent_on_cpu(self):
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu")
        for p in agent.actor.parameters():
            self.assertEqual(p.device.type, "cpu")


# --------------------------------------------------------------------- #
# Test Group 2: Preprocessor -> Agent end-to-end                        #
# --------------------------------------------------------------------- #
class TestPreprocessorToAgent(unittest.TestCase):
    """
    Feed raw batches (list of list of list of int) through the real
    IntegerStatePreprocessor, then through the agent.

    This is the realistic path: the GA and the dataloader both produce
    data in this nested-list form, and the preprocessor converts it to
    the padded tensor expected by the actor.
    """

    def setUp(self):
        self.cfg = make_fake_config(num_rows=3, max_len=30, max_gaps=5)
        self.agent = build_grpo_agent(self.cfg, device="cpu", n_layers=1)
        self.preprocessor = IntegerStatePreprocessor(self.cfg, device="cpu")

    def test_full_pipeline_on_uniform_batch(self):
        """
        Batch of 2 sub-boards, 3 rows each, 10 columns each.
        """
        raw_batch = [
            # Sub-board 0
            [[1, 2, 3, 4, 1, 2, 3, 4, 1, 2],
             [1, 3, 2, 4, 1, 3, 2, 4, 1, 3],
             [2, 1, 4, 3, 2, 1, 4, 3, 2, 1]],
            # Sub-board 1
            [[4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
             [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
             [2, 3, 2, 3, 2, 3, 2, 3, 2, 3]],
        ]

        # Preprocess (the agent.get_action expects a numpy array).
        state_tensor = self.preprocessor(raw_batch, sanitize=True)
        state_np = state_tensor.cpu().numpy()

        # Stochastic sampling path
        actions = self.agent.get_action(state_np, deterministic=False)
        self.assertEqual(actions.shape, state_np.shape)
        # Actions must be integers in [0, max_gaps].
        self.assertGreaterEqual(actions.min(), 0)
        self.assertLessEqual(actions.max(), self.cfg.MAX_GAPS_PER_POS)

    def test_pipeline_with_variable_length_sequences(self):
        """
        Realistic case: sub-boards contain sequences of different lengths.
        The preprocessor pads them, and the backbone/adapter must respect
        the padding via the mask.
        """
        raw_batch = [
            [[1, 2, 3, 4, 1],            # len 5
             [1, 2, 3, 4, 1, 2, 3],      # len 7
             [2, 1, 4]],                  # len 3
        ]

        state_tensor = self.preprocessor(raw_batch, sanitize=True)
        state_np = state_tensor.cpu().numpy()

        # Preprocessor pads to the max length in the batch (7).
        self.assertEqual(state_np.shape, (1, 3, 7))

        actions = self.agent.get_action(state_np, deterministic=False)
        self.assertEqual(actions.shape, (1, 3, 7))

        # Key property: at positions where the state was padding, the
        # adapter must have produced action = 0.
        padding_positions = state_np == self.cfg.PADDING_TOKEN
        actions_at_padding = actions[padding_positions]
        self.assertTrue(
            (actions_at_padding == 0).all(),
            f"Non-zero actions at padding: {actions_at_padding}"
        )

    def test_deterministic_vs_stochastic(self):
        """
        Deterministic mode returns the mode (argmax) of the distribution;
        it must be reproducible, while stochastic mode must show variety.
        """
        raw_batch = [
            [[1, 2, 3, 4, 1, 2, 3, 4],
             [1, 3, 2, 4, 1, 3, 2, 4],
             [2, 1, 4, 3, 2, 1, 4, 3]],
        ]
        state_tensor = self.preprocessor(raw_batch, sanitize=True)
        state_np = state_tensor.cpu().numpy()

        # Deterministic: two calls must give identical results.
        a1 = self.agent.get_action(state_np, deterministic=True)
        a2 = self.agent.get_action(state_np, deterministic=True)
        self.assertTrue((a1 == a2).all())

        # Stochastic: across many samples we should see at least some
        # variety. We sample 20 times; if everything is identical the
        # distribution is degenerate.
        torch.manual_seed(123)
        samples = [
            self.agent.get_action(state_np, deterministic=False)
            for _ in range(20)
        ]
        all_equal = all((s == samples[0]).all() for s in samples[1:])
        self.assertFalse(
            all_equal,
            "Stochastic sampling produced 20 identical outputs; "
            "the distribution appears degenerate."
        )

    def test_pipeline_works_with_sanitize_false(self):
        """
        When sanitize=False, existing gap tokens are preserved. The
        pipeline should still run.
        """
        raw_batch = [
            [[1, 2, 5, 3, 4],   # '5' is the gap token
             [1, 2, 3, 5, 4],
             [5, 1, 2, 3, 4]],
        ]
        state_tensor = self.preprocessor(raw_batch, sanitize=False)
        state_np = state_tensor.cpu().numpy()
        actions = self.agent.get_action(state_np, deterministic=True)
        self.assertEqual(actions.shape, state_np.shape)


# --------------------------------------------------------------------- #
# Test Group 3: Save / Load round-trip                                  #
# --------------------------------------------------------------------- #
class TestSaveLoad(unittest.TestCase):
    """
    GRPO_Agent.save / load must round-trip the full stack, including the
    new backbone. The state_dict keys of nn.Module subclasses are
    hierarchical; as long as the module structure of the actor is
    consistent, load should reproduce identical outputs.
    """

    def test_save_load_roundtrip_produces_identical_logits(self):
        import tempfile
        import os

        cfg = make_fake_config(num_rows=3, max_len=30, max_gaps=5)
        agent1 = build_grpo_agent(cfg, device="cpu", n_layers=1)
        agent1.actor.eval()

        # Grab a deterministic output BEFORE save.
        x = torch.randint(0, cfg.VOCAB_SIZE, (2, 3, 10))
        mask = x != cfg.PADDING_TOKEN
        with torch.no_grad():
            dist_before = agent1.actor.get_distribution(x, mask=mask)
            probs_before = dist_before.probs.clone()

        # Save to a temp file.
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "agent.pt")
            agent1.save(path)

            # Build a fresh agent with SAME architecture but random init.
            agent2 = build_grpo_agent(cfg, device="cpu", n_layers=1)
            agent2.actor.eval()

            # Before loading, outputs differ (random init).
            with torch.no_grad():
                dist_pre_load = agent2.actor.get_distribution(x, mask=mask)
                probs_pre_load = dist_pre_load.probs
            self.assertFalse(
                torch.allclose(probs_before, probs_pre_load, atol=1e-6),
                "Freshly-built agent accidentally matches saved agent "
                "before loading"
            )

            # Load and re-evaluate.
            agent2.load(path)
            agent2.actor.eval()
            with torch.no_grad():
                dist_after = agent2.actor.get_distribution(x, mask=mask)
                probs_after = dist_after.probs

            self.assertTrue(
                torch.allclose(probs_before, probs_after, atol=1e-6),
                "Save/load round-trip did not reproduce identical outputs"
            )


# --------------------------------------------------------------------- #
# Test Group 5: CategoricalMSA_Actor override                           #
# --------------------------------------------------------------------- #
class TestCategoricalActorOverride(unittest.TestCase):
    """
    Document and validate why we need CategoricalMSA_Actor.

    PyTorch's Categorical.mean returns NaN by design, because the
    arithmetic mean of class indices has no canonical meaning. The base
    MSA_Actor implements deterministic mode as `dist.mean`, which works
    for Gaussian but produces NaN for Categorical. Our subclass uses
    `dist.mode` (argmax of probabilities) instead.
    """

    def test_base_actor_mean_is_nan_for_categorical(self):
        """Regression test: documents the upstream limitation."""
        from torch.distributions import Categorical
        logits = torch.randn(2, 3, 5)
        dist = Categorical(logits=logits)
        # This is a PyTorch design choice, not a bug we can fix upstream.
        self.assertTrue(torch.isnan(dist.mean).all())

    def test_override_returns_mode(self):
        """Our override returns the argmax, an int in [0, max_gaps]."""
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1)
        agent.actor.eval()
        x = torch.randint(0, cfg.VOCAB_SIZE, (2, 3, 10))
        mask = x != cfg.PADDING_TOKEN
        actions = agent.actor.get_action(x, mask=mask, deterministic=True)

        self.assertEqual(actions.dtype, torch.long)
        self.assertFalse(torch.isnan(actions.float()).any())
        self.assertGreaterEqual(actions.min().item(), 0)
        self.assertLessEqual(actions.max().item(), cfg.MAX_GAPS_PER_POS)

    def test_override_matches_argmax_of_probs(self):
        """The mode must coincide with the argmax of the probabilities."""
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1)
        agent.actor.eval()
        x = torch.randint(0, cfg.VOCAB_SIZE, (1, 3, 8))
        mask = x != cfg.PADDING_TOKEN

        dist = agent.actor.get_distribution(x, mask=mask)
        expected = dist.probs.argmax(dim=-1)
        got = agent.actor.get_action(x, mask=mask, deterministic=True)
        self.assertTrue((expected == got).all())


# --------------------------------------------------------------------- #
# Test Group 6: GPU compatibility (skipped if no CUDA)                  #
# --------------------------------------------------------------------- #
class TestCUDACompatibility(unittest.TestCase):

    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA not available on this machine"
    )
    def test_agent_runs_on_cuda(self):
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cuda", n_layers=1)
        # Check all params landed on GPU.
        for p in agent.actor.parameters():
            self.assertEqual(p.device.type, "cuda")

        # A minimal forward pass.
        x = torch.randint(0, cfg.VOCAB_SIZE, (2, 3, 10)).cuda().cpu().numpy()
        actions = agent.get_action(x, deterministic=True)
        self.assertEqual(actions.shape, (2, 3, 10))


if __name__ == "__main__":
    unittest.main(verbosity=2)