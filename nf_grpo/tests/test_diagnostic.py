"""
Unit tests for the diagnostics module.

Covers:
    * decoder construction from config
    * decode_sequence with and without padding stripping
    * FASTA writer produces a valid file
    * action_histogram and empirical_entropy correctness
    * DiagnosticDumper end-to-end with a fake env and fake batch

Run:
    python -m unittest nf_grpo.tests.test_diagnostics -v
"""
from __future__ import annotations

import json
import math
import tempfile
import types
import unittest
from pathlib import Path

import torch

from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.utils.diagnostics import (
    DiagnosticDumper,
    action_histogram,
    build_decoder,
    decode_sequence,
    empirical_entropy,
    write_fasta,
)


# --------------------------------------------------------------------- #
# Fakes                                                                 #
# --------------------------------------------------------------------- #
def make_fake_config() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        AGENT_WINDOW_ROW=3,
        AGENT_WINDOW_COLUMN=20,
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


class FakeVectorizedEnv:
    """Minimal stand-in for VectorizedEnvironment."""

    def __init__(self, config):
        self.gap_token = config.GAP_TOKEN
        self.pad_token = config.PADDING_TOKEN

    def reconstruct_alignment(self, raw_seqs, gap_counts):
        B, R, L = raw_seqs.shape
        shifts = torch.cumsum(gap_counts, dim=2)
        final_idx = (
            torch.arange(L, device=raw_seqs.device).view(1, 1, L) + shifts
        )
        max_len = int(final_idx.max().item()) + 1
        canvas = torch.full(
            (B, R, max_len), self.gap_token,
            device=raw_seqs.device, dtype=torch.long,
        )
        canvas.scatter_(2, final_idx, raw_seqs)
        return canvas

    def evaluate_batch(self, raw_seqs, gap_counts):
        aligned = self.reconstruct_alignment(raw_seqs, gap_counts)
        is_gap = aligned == self.gap_token
        rewards = -(aligned.shape[2] - is_gap.float().sum(dim=(1, 2)))
        return rewards, {
            "SP": float(rewards.mean().item()),
            "CS": 0.0,
            "AL": float(aligned.shape[2]),
            "EM": 0.0,
        }


class FakeWriter:
    """TensorBoard SummaryWriter stub that records calls."""
    def __init__(self):
        self.text_events = []
        self.scalar_events = []

    def add_text(self, tag, text, global_step):
        self.text_events.append((tag, text, global_step))

    def add_scalar(self, tag, value, global_step):
        self.scalar_events.append((tag, float(value), global_step))


class FakePreprocessor:
    """
    Mimics IntegerStatePreprocessor enough for the dumper.
    Converts a list-of-list-of-lists into a padded tensor.
    """

    def __init__(self, config, device="cpu"):
        self.device = device
        self.padding_idx = config.PADDING_TOKEN
        self.gap_idx = config.GAP_TOKEN

    def _extract_raw(self, batch_data):
        if torch.is_tensor(batch_data):
            return batch_data.cpu().numpy().tolist()
        return list(batch_data)

    def __call__(self, batch_data, sanitize=True):
        raw = self._extract_raw(batch_data)
        max_len = max(len(seq) for board in raw for seq in board)
        B = len(raw)
        R = len(raw[0])
        out = torch.full((B, R, max_len), self.padding_idx, dtype=torch.long)
        for b, board in enumerate(raw):
            for r, seq in enumerate(board):
                if sanitize:
                    seq = [x for x in seq if x != self.gap_idx]
                out[b, r, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out.to(self.device)


# --------------------------------------------------------------------- #
# Group 1: Decoder & decoding                                           #
# --------------------------------------------------------------------- #
class TestDecoderBuild(unittest.TestCase):

    def test_build_from_nucleotide_decoding(self):
        cfg = make_fake_config()
        dec = build_decoder(cfg)
        self.assertEqual(dec[1], "A")
        self.assertEqual(dec[5], "-")

    def test_build_falls_back_to_nucleotides_map(self):
        cfg = types.SimpleNamespace(NUCLEOTIDES_MAP={
            "A": 1, "T": 2, "-": 5,
        })
        dec = build_decoder(cfg)
        self.assertIn(1, dec)
        self.assertEqual(dec[1], "A")
        self.assertEqual(dec[5], "-")

    def test_build_raises_without_mapping(self):
        cfg = types.SimpleNamespace()
        with self.assertRaises(ValueError):
            build_decoder(cfg)


class TestDecodeSequence(unittest.TestCase):

    def setUp(self):
        self.decoder = {0: "P", 1: "A", 2: "T", 3: "C", 4: "G", 5: "-"}

    def test_basic_decoding(self):
        out = decode_sequence([1, 2, 3, 4], self.decoder)
        self.assertEqual(out, "ATCG")

    def test_padding_stripped_by_default(self):
        out = decode_sequence([1, 2, 0, 0], self.decoder)
        self.assertEqual(out, "AT")

    def test_padding_preserved_when_requested(self):
        out = decode_sequence(
            [1, 2, 0, 0], self.decoder, strip_padding=False
        )
        self.assertEqual(out, "ATPP")

    def test_internal_padding_not_stripped(self):
        # Only trailing padding is stripped; internal stays visible.
        out = decode_sequence([1, 0, 2], self.decoder)
        self.assertEqual(out, "APT")

    def test_unknown_index_becomes_x(self):
        out = decode_sequence([1, 99, 2], self.decoder)
        self.assertEqual(out, "AXT")

    def test_accepts_tensor_input(self):
        out = decode_sequence(
            torch.tensor([1, 2, 3]), self.decoder
        )
        self.assertEqual(out, "ATC")


# --------------------------------------------------------------------- #
# Group 2: FASTA writer                                                 #
# --------------------------------------------------------------------- #
class TestWriteFasta(unittest.TestCase):

    def test_writes_valid_fasta(self):
        records = [
            ("seq1", "ATCGATCG"),
            ("seq2", "GGCCAATT"),
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "out.fasta"
            write_fasta(path, records, width=4)
            content = path.read_text()
        self.assertIn(">seq1", content)
        self.assertIn(">seq2", content)
        # Width=4 means each sequence wraps after 4 chars.
        self.assertIn("ATCG\nATCG", content)

    def test_creates_parent_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "deep" / "nested" / "out.fasta"
            write_fasta(path, [("s", "AA")])
            self.assertTrue(path.exists())


# --------------------------------------------------------------------- #
# Group 3: Histograms & entropy                                         #
# --------------------------------------------------------------------- #
class TestActionHistogram(unittest.TestCase):

    def test_counts_all_bins(self):
        actions = torch.tensor([0, 0, 1, 2, 5])
        hist = action_histogram(actions, max_gaps=5)
        self.assertEqual(hist, {0: 2, 1: 1, 2: 1, 3: 0, 4: 0, 5: 1})

    def test_empty_tensor(self):
        actions = torch.tensor([], dtype=torch.long)
        hist = action_histogram(actions, max_gaps=3)
        self.assertEqual(hist, {0: 0, 1: 0, 2: 0, 3: 0})


class TestEmpiricalEntropy(unittest.TestCase):

    def test_constant_action_has_zero_entropy(self):
        actions = torch.zeros(10, dtype=torch.long)
        self.assertAlmostEqual(
            empirical_entropy(actions, max_gaps=5), 0.0, places=6
        )

    def test_uniform_actions_yield_log_n(self):
        # 6 actions, each appears 10 times -> entropy = log(6)
        actions = torch.tensor(
            [0] * 10 + [1] * 10 + [2] * 10 +
            [3] * 10 + [4] * 10 + [5] * 10,
            dtype=torch.long,
        )
        h = empirical_entropy(actions, max_gaps=5)
        self.assertAlmostEqual(h, math.log(6), places=5)

    def test_entropy_empty(self):
        actions = torch.tensor([], dtype=torch.long)
        self.assertEqual(empirical_entropy(actions, max_gaps=3), 0.0)


# --------------------------------------------------------------------- #
# Group 4: DiagnosticDumper end-to-end                                  #
# --------------------------------------------------------------------- #
class TestDiagnosticDumper(unittest.TestCase):

    def _make_fixture(self, tmpdir: Path):
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        env = FakeVectorizedEnv(cfg)
        preprocessor = FakePreprocessor(cfg, device="cpu")

        # Build a batch: 2 sub-boards, 3 rows each, 8 columns.
        fixed_batch = [
            [[1, 2, 3, 4, 1, 2, 3, 4],
             [1, 3, 2, 4, 1, 3, 2, 4],
             [2, 1, 4, 3, 2, 1, 4, 3]],
            [[4, 4, 4, 4, 4, 4, 4, 4],
             [1, 1, 1, 1, 1, 1, 1, 1],
             [2, 3, 2, 3, 2, 3, 2, 3]],
        ]

        dumper = DiagnosticDumper(
            agent=agent,
            env=env,
            preprocessor=preprocessor,
            fixed_batch=fixed_batch,
            decoder=build_decoder(cfg),
            output_dir=tmpdir / "diag",
            writer=FakeWriter(),
            max_gaps=cfg.MAX_GAPS_PER_POS,
            padding_idx=cfg.PADDING_TOKEN,
        )
        return dumper

    def test_dump_creates_files(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            dumper = self._make_fixture(tmpdir)
            summary = dumper.dump(epoch=1)

            # dump() completed; check the filesystem artifacts.
            epoch_dir = tmpdir / "diag" / "epoch_001"
            self.assertTrue(epoch_dir.exists())
            self.assertTrue((epoch_dir / "raw_input.fasta").exists())
            self.assertTrue(
                (epoch_dir / "alignments_deterministic.fasta").exists()
            )
            self.assertTrue(
                (epoch_dir / "alignments_stochastic.fasta").exists()
            )
            self.assertTrue((epoch_dir / "summary.json").exists())

            # Summary JSON must be valid.
            self.assertEqual(summary["epoch"], 1)
            self.assertEqual(summary["batch_size"], 2)
            self.assertEqual(len(summary["per_sample"]), 2)

    def test_dump_emits_tensorboard_events(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            dumper = self._make_fixture(tmpdir)
            dumper.dump(epoch=1)

            writer: FakeWriter = dumper.writer
            # At least one text event per board (capped at 5).
            text_tags = [tag for tag, _, _ in writer.text_events]
            self.assertTrue(any("alignment_board_0" in t for t in text_tags))
            self.assertTrue(any("alignment_board_1" in t for t in text_tags))
            # Scalar events for aggregated rewards & entropies.
            scalar_tags = [tag for tag, _, _ in writer.scalar_events]
            self.assertIn("diagnostics/det_avg_reward", scalar_tags)
            self.assertIn("diagnostics/stoch_avg_reward", scalar_tags)
            self.assertIn("diagnostics/det_avg_entropy", scalar_tags)

    def test_fasta_files_have_correct_shape(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            dumper = self._make_fixture(tmpdir)
            dumper.dump(epoch=1)

            raw = (tmpdir / "diag" / "epoch_001" / "raw_input.fasta").read_text()
            # 2 boards * 3 rows = 6 sequences.
            headers = [line for line in raw.splitlines() if line.startswith(">")]
            self.assertEqual(len(headers), 6)

    def test_summary_json_structure(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            dumper = self._make_fixture(tmpdir)
            dumper.dump(epoch=1)

            summary_path = tmpdir / "diag" / "epoch_001" / "summary.json"
            data = json.loads(summary_path.read_text())

        # Structural checks.
        self.assertIn("deterministic", data)
        self.assertIn("stochastic", data)
        self.assertIn("per_sample", data)
        for key in ["avg_reward", "avg_entropy",
                    "global_action_histogram", "env_metrics"]:
            self.assertIn(key, data["deterministic"])

        # Per-sample must have histograms and entropies.
        for s in data["per_sample"]:
            self.assertIn("action_histogram_deterministic", s)
            self.assertIn("empirical_entropy_deterministic", s)

    def test_multiple_epochs_create_separate_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            dumper = self._make_fixture(tmpdir)
            dumper.dump(epoch=1)
            dumper.dump(epoch=5)
            dumper.dump(epoch=10)

            root = tmpdir / "diag"
            subdirs = sorted(p.name for p in root.iterdir() if p.is_dir())
            self.assertEqual(
                subdirs, ["epoch_001", "epoch_005", "epoch_010"]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)