"""
Tests for the warm-start pipeline:

* Group 1: alignment_to_gap_counts correctness
* Group 2: WarmStartDataset loading
* Group 3: SupervisedWarmStartTrainer training step
"""
from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.data.build_warmstart_dataset import alignment_to_gap_counts
from nf_grpo.data.warmstart_dataset import WarmStartDataset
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
    )


# --------------------------------------------------------------------- #
# Group 1: alignment_to_gap_counts                                       #
# --------------------------------------------------------------------- #
class TestAlignmentToGapCounts(unittest.TestCase):
    """
    Verify that the MUSCLE-output-to-gap-counts converter correctly
    maps "gaps before each position" semantics.
    """

    def test_no_gaps_returns_zeros(self):
        gc, clipped = alignment_to_gap_counts(
            original="ATCG", aligned="ATCG", length=4
        )
        np.testing.assert_array_equal(gc, [0, 0, 0, 0])
        self.assertEqual(clipped, 0)

    def test_single_gap_before_first(self):
        """Leading gap: counted BEFORE position 0."""
        gc, clipped = alignment_to_gap_counts(
            original="ATCG", aligned="-ATCG", length=4
        )
        np.testing.assert_array_equal(gc, [1, 0, 0, 0])
        self.assertEqual(clipped, 0)

    def test_gap_in_middle(self):
        """Gap inserted between T and C."""
        gc, clipped = alignment_to_gap_counts(
            original="ATCG", aligned="AT-CG", length=4
        )
        # '-' appears before C (index 2) so gc[2] = 1.
        np.testing.assert_array_equal(gc, [0, 0, 1, 0])
        self.assertEqual(clipped, 0)

    def test_trailing_gap_dropped(self):
        """Gap after last nucleotide cannot be represented; must drop."""
        gc, clipped = alignment_to_gap_counts(
            original="ATCG", aligned="ATCG-", length=4
        )
        np.testing.assert_array_equal(gc, [0, 0, 0, 0])
        self.assertEqual(clipped, 0)

    def test_multiple_gaps_same_position(self):
        """Three consecutive gaps before 'C' -> gc[2] = 3."""
        gc, clipped = alignment_to_gap_counts(
            original="ATCG", aligned="AT---CG", length=4
        )
        np.testing.assert_array_equal(gc, [0, 0, 3, 0])
        self.assertEqual(clipped, 0)

    def test_clip_at_max_gaps(self):
        """6 consecutive gaps get clipped to 5; clipped count is 1."""
        gc, clipped = alignment_to_gap_counts(
            original="ATCG", aligned="AT------CG", length=4,
            max_gaps=5,
        )
        np.testing.assert_array_equal(gc, [0, 0, 5, 0])
        self.assertEqual(clipped, 1)

    def test_length_padding(self):
        """If original is shorter than `length`, extra entries are 0."""
        gc, clipped = alignment_to_gap_counts(
            original="ATCG", aligned="ATCG", length=10
        )
        self.assertEqual(gc.shape, (10,))
        np.testing.assert_array_equal(gc, [0] * 10)

    def test_length_mismatch_raises(self):
        """If aligned resolves wrong number of nucleotides, raise."""
        with self.assertRaises(ValueError):
            alignment_to_gap_counts(
                original="ATCG", aligned="ATC", length=4
            )


# --------------------------------------------------------------------- #
# Group 2: WarmStartDataset                                              #
# --------------------------------------------------------------------- #
class TestWarmStartDataset(unittest.TestCase):
    """Validate HDF5 load semantics."""

    def _make_fake_h5(self, tmpdir: Path, n: int = 5) -> Path:
        path = tmpdir / "ws.h5"
        rng = np.random.default_rng(42)
        states = rng.integers(0, 5, size=(n, 3, 30), dtype=np.uint8)
        targets = rng.integers(0, 6, size=(n, 3, 30), dtype=np.uint8)
        with h5py.File(path, "w") as hf:
            hf.create_dataset("states", data=states)
            hf.create_dataset("targets", data=targets)
            hf.attrs["max_gaps"] = 5
        return path

    def test_length_and_shape(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._make_fake_h5(Path(td), n=5)
            ds = WarmStartDataset(str(path))
            try:
                self.assertEqual(len(ds), 5)
                self.assertEqual(ds.board_shape, (3, 30))
                self.assertEqual(ds.max_gaps, 5)
            finally:
                ds.close()

    def test_item_is_long_tensor(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._make_fake_h5(Path(td), n=3)
            ds = WarmStartDataset(str(path))
            try:
                state, target = ds[0]
                self.assertEqual(state.dtype, torch.long)
                self.assertEqual(target.dtype, torch.long)
                self.assertEqual(state.shape, (3, 30))
                self.assertEqual(target.shape, (3, 30))
            finally:
                ds.close()

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            WarmStartDataset("/nonexistent/path/file.h5")

    def test_close_allows_cleanup(self):
        """
        REGRESSION TEST: on Windows, a TemporaryDirectory cannot be
        removed if an HDF5 handle is still open inside it. This test
        ensures ds.close() actually releases the handle.
        """
        import tempfile as _tmp
        td = _tmp.TemporaryDirectory()
        try:
            path = self._make_fake_h5(Path(td.name), n=3)
            ds = WarmStartDataset(str(path))
            _ = ds[0]           # force open
            ds.close()
            ds.close()          # second call must be a no-op
        finally:
            # This will raise on Windows if the handle is still open.
            td.cleanup()


# --------------------------------------------------------------------- #
# Group 3: SupervisedWarmStartTrainer                                    #
# --------------------------------------------------------------------- #
class TestSupervisedWarmStartTrainer(unittest.TestCase):

    def _make_agent(self):
        cfg = make_fake_config()
        return build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)

    def test_train_step_returns_metrics(self):
        agent = self._make_agent()
        trainer = SupervisedWarmStartTrainer(
            agent, config=SupervisedConfig(lr=1e-3),
            device="cpu",
        )
        state = torch.randint(0, 5, (2, 3, 30))
        target = torch.randint(0, 6, (2, 3, 30))
        metrics = trainer.train_step(state, target)
        for k in ("loss", "accuracy", "perplexity"):
            self.assertIn(k, metrics)
            self.assertIsInstance(metrics[k], float)

    def test_loss_decreases_on_repeated_batch(self):
        """
        Fit a single (state, target) pair repeatedly. Loss MUST decrease
        — if it doesn't, something is wrong with the training loop.
        """
        agent = self._make_agent()
        trainer = SupervisedWarmStartTrainer(
            agent, config=SupervisedConfig(lr=1e-2),
            device="cpu",
        )
        torch.manual_seed(0)
        state = torch.randint(1, 5, (1, 3, 10))   # short for speed
        target = torch.randint(0, 6, (1, 3, 10))

        initial = trainer.train_step(state, target)["loss"]
        for _ in range(30):
            trainer.train_step(state, target)
        final = trainer.train_step(state, target)["loss"]

        self.assertLess(
            final, initial,
            f"Loss should decrease: initial={initial:.4f}, final={final:.4f}"
        )

    def test_evaluate_does_not_update_weights(self):
        agent = self._make_agent()
        trainer = SupervisedWarmStartTrainer(agent, device="cpu")
        state = torch.randint(1, 5, (2, 3, 30))
        target = torch.randint(0, 6, (2, 3, 30))

        before = [p.clone() for p in agent.actor.parameters()]
        trainer.evaluate(state, target)
        after = list(agent.actor.parameters())

        for b, a in zip(before, after):
            torch.testing.assert_close(b, a)


if __name__ == "__main__":
    unittest.main(verbosity=2)