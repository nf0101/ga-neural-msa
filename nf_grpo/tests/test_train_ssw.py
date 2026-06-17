"""
Integration test for `load_backbone_from_warmstart` in train_ssw.

The key contract: given a Phase-A warmstart checkpoint (which stores
`actor_state_dict` with keys prefixed by `backbone.` and `adapter.`),
we can extract only the backbone weights and load them into a
standalone MSATransformerBackbone.
"""
from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path

import torch

from nf_grpo.agent.backbone.msa_transformer import MSATransformerBackbone
from nf_grpo.agent.factory import build_grpo_agent
from nf_grpo.train_ssw import load_backbone_from_warmstart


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


class TestLoadBackboneFromWarmstart(unittest.TestCase):

    def _make_warmstart_ckpt(self, tmpdir: Path) -> Path:
        """Build a Phase-A-style checkpoint from a fresh agent."""
        cfg = make_fake_config()
        agent = build_grpo_agent(cfg, device="cpu", n_layers=1, dropout=0.0)
        ckpt_path = tmpdir / "warmstart_final.pt"
        torch.save(
            {"actor_state_dict": agent.actor.state_dict()},
            ckpt_path,
        )
        return ckpt_path

    def _make_matching_backbone(self) -> MSATransformerBackbone:
        """Backbone with the same config as the one inside the agent.

        IMPORTANT: uses vocab_size+1 safety pad to match what the
        `build_grpo_agent` factory produces, otherwise the state dict
        load fails with a shape mismatch on token_embedding.weight.
        """
        cfg = make_fake_config()
        return MSATransformerBackbone(
            vocab_size=cfg.VOCAB_SIZE + 1,
            num_rows=cfg.AGENT_WINDOW_ROW,
            max_len=cfg.AGENT_WINDOW_COLUMN + 16,
            d_model=128,
            n_layers=1,
            n_heads=4,
            d_ff=512,
            dropout=0.0,
            padding_idx=cfg.PADDING_TOKEN,
        )

    def test_loads_successfully(self):
        import logging
        logger = logging.getLogger("test_train_ssw")

        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            ckpt = self._make_warmstart_ckpt(tmpdir)
            backbone = self._make_matching_backbone()

            # Grab a snapshot BEFORE loading to confirm weights change.
            before_some = {
                name: p.detach().clone()
                for name, p in list(backbone.named_parameters())[:3]
            }

            load_backbone_from_warmstart(
                backbone, str(ckpt), device="cpu", logger=logger
            )

            # Weights must have CHANGED from random init.
            any_changed = False
            for name, p in backbone.named_parameters():
                if name in before_some:
                    if not torch.allclose(
                        before_some[name], p.detach(), atol=1e-7
                    ):
                        any_changed = True
                        break
            self.assertTrue(
                any_changed,
                "Backbone parameters unchanged after warmstart load. "
                "Either prefix extraction failed or state_dict matched "
                "initial random init (improbable)."
            )

    def test_raises_on_missing_key(self):
        import logging
        logger = logging.getLogger("test_train_ssw")
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            bogus_ckpt = tmpdir / "bogus.pt"
            torch.save({"random_key": "garbage"}, bogus_ckpt)
            backbone = self._make_matching_backbone()
            with self.assertRaises(KeyError):
                load_backbone_from_warmstart(
                    backbone, str(bogus_ckpt), device="cpu", logger=logger
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)