"""
Unit tests for MSATransformerBackbone.

Run from the project root (the directory that contains both
`nf_grpo/` and `ppo_grpo/`):

    python -m unittest nf_grpo.tests.test_msa_transformer -v

Or, with pytest:

    pytest nf_grpo/tests/test_msa_transformer.py -v
"""
import unittest

import torch

from nf_grpo.agent.backbone.msa_transformer import (
    MSATransformerBackbone,
    MSATransformerBlock,
    TiedRowAttention,
    ColumnAttention,
)
from ppo_grpo.agent.interfaces import IMSABackbone


# --------------------------------------------------------------------- #
# Test Group 1: Interface compliance & construction                     #
# --------------------------------------------------------------------- #
class TestInterfaceCompliance(unittest.TestCase):

    def test_is_subclass_of_interface(self):
        self.assertTrue(issubclass(MSATransformerBackbone, IMSABackbone))

    def test_output_dim_property(self):
        backbone = MSATransformerBackbone(
            num_rows=3, vocab_size=7, max_len=50, d_model=64
        )
        self.assertEqual(backbone.output_dim, 64)

    def test_rejects_d_model_not_divisible_by_heads(self):
        with self.assertRaises(ValueError):
            MSATransformerBackbone(
                num_rows=3, vocab_size=7, max_len=50,
                d_model=64, n_heads=5,  # 64 % 5 != 0
            )

    def test_default_d_ff_is_4x_d_model(self):
        # d_ff is internal, but we can probe the first block's FFN.
        backbone = MSATransformerBackbone(
            num_rows=3, vocab_size=7, max_len=50, d_model=64
        )
        ffn = backbone.layers[0].ffn.net[0]  # first Linear of FFN
        self.assertEqual(ffn.out_features, 256)  # 4 * 64


# --------------------------------------------------------------------- #
# Test Group 2: Forward pass shape & dtype                              #
# --------------------------------------------------------------------- #
class TestForwardShapes(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.backbone = MSATransformerBackbone(
            num_rows=3, vocab_size=7, max_len=50,
            d_model=64, n_layers=2, n_heads=4, dropout=0.0,
        )
        self.backbone.eval()  # disable dropout for deterministic shapes

    def test_basic_forward_shape(self):
        x = torch.randint(0, 7, (2, 3, 30))
        out = self.backbone(x)
        self.assertEqual(tuple(out.shape), (2, 3, 30, 64))
        self.assertEqual(out.dtype, torch.float32)

    def test_variable_batch_sizes(self):
        for B in [1, 4, 8]:
            x = torch.randint(0, 7, (B, 3, 30))
            out = self.backbone(x)
            self.assertEqual(out.shape[0], B)

    def test_variable_length_within_max(self):
        for L in [10, 30, 50]:
            x = torch.randint(0, 7, (2, 3, L))
            out = self.backbone(x)
            self.assertEqual(out.shape[2], L)

    def test_rejects_length_above_max(self):
        x = torch.randint(0, 7, (2, 3, 51))  # max_len=50
        with self.assertRaises(ValueError):
            self.backbone(x)

    def test_rejects_too_many_rows(self):
        x = torch.randint(0, 7, (2, 4, 30))  # num_rows=3
        with self.assertRaises(ValueError):
            self.backbone(x)

    def test_rejects_wrong_rank(self):
        x = torch.randint(0, 7, (3, 30))  # 2D, missing batch
        with self.assertRaises(ValueError):
            self.backbone(x)


# --------------------------------------------------------------------- #
# Test Group 3: Tied row attention correctness                          #
# --------------------------------------------------------------------- #
class TestTiedRowAttentionProperties(unittest.TestCase):
    """
    Critical numerical properties of the tied row attention.

    The tied attention map is the SUM of per-row Q K^T. This has two
    testable consequences:

      1. The attention map is INVARIANT under permutation of rows,
         because addition is commutative. Permuting the rows of the
         input produces the same attention map, so after un-permuting
         the output, we should recover the same tensor.

      2. Padding keys are masked out.
    """

    def setUp(self):
        torch.manual_seed(42)
        self.attn = TiedRowAttention(d_model=32, n_heads=4, dropout=0.0)
        self.attn.eval()

    def test_row_permutation_equivariance(self):
        """
        If we permute the rows of the input, the output should be the
        same tensor with rows permuted identically.

        This is a defining property of tied row attention: the attention
        map depends on the rows via a sum, which is permutation-invariant.
        Therefore for any permutation P:
            TiedRowAttn(P(x)) == P(TiedRowAttn(x))
        """
        B, R, L, D = 2, 4, 6, 32
        x = torch.randn(B, R, L, D)
        perm = torch.tensor([2, 0, 3, 1])  # an arbitrary permutation

        out_direct = self.attn(x)
        out_permuted_input = self.attn(x[:, perm, :, :])

        # Un-permute the output: out_permuted_input[:, inv_perm]
        # should equal out_direct.
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(R)
        out_unpermuted = out_permuted_input[:, inv_perm, :, :]

        self.assertTrue(
            torch.allclose(out_direct, out_unpermuted, atol=1e-5),
            f"Max diff: {(out_direct - out_unpermuted).abs().max()}"
        )

    def test_mask_suppresses_padded_keys(self):
        """
        A column that is padding in EVERY row must receive near-zero
        attention weight from any query.
        """
        B, R, L, D = 1, 3, 5, 32
        x = torch.randn(B, R, L, D)
        # Mark column 4 as padding in all rows.
        mask = torch.ones(B, R, L, dtype=torch.bool)
        mask[:, :, 4] = False

        # We cannot directly access the attention weights from outside
        # (they are internal to the forward). So we check the end-to-end
        # behavior: perturbing the padded KEY position must not change
        # the output at any query position.
        out_original = self.attn(x, attention_mask=mask)

        x_perturbed = x.clone()
        # Perturb only the padded column. Since it's masked as a key,
        # the output should be invariant.
        x_perturbed[:, :, 4, :] += torch.randn(B, R, D)
        out_perturbed = self.attn(x_perturbed, attention_mask=mask)

        # The output AT the padded column may change (because that column
        # is still a VALID QUERY). But at OTHER (valid) columns, the
        # output must be unchanged.
        diff_at_valid = (out_original[:, :, :4, :]
                         - out_perturbed[:, :, :4, :]).abs().max()
        self.assertLess(
            diff_at_valid.item(), 1e-5,
            f"Padded key affected valid query output: diff={diff_at_valid}"
        )

    def test_tied_attention_is_shared_across_rows(self):
        """
        Property: after a forward pass, the UPDATE applied to each row
        (i.e., output - pre-attention residual stream) is computed with
        the same attention weights for every row. We can verify this
        by checking that if all rows have identical V, all rows have
        identical output.
        """
        B, R, L, D = 1, 3, 4, 32
        # Identical rows: the output must be identical across rows.
        single_row = torch.randn(B, 1, L, D)
        x = single_row.expand(B, R, L, D).contiguous()

        out = self.attn(x)
        row_0 = out[:, 0]
        for r in range(1, R):
            self.assertTrue(
                torch.allclose(row_0, out[:, r], atol=1e-5),
                f"Row {r} differs from row 0 on identical input"
            )


# --------------------------------------------------------------------- #
# Test Group 4: Column attention correctness                            #
# --------------------------------------------------------------------- #
class TestColumnAttention(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(7)
        self.attn = ColumnAttention(d_model=32, n_heads=4, dropout=0.0)
        self.attn.eval()

    def test_shape_preservation(self):
        x = torch.randn(2, 3, 6, 32)
        out = self.attn(x)
        self.assertEqual(out.shape, x.shape)

    def test_columns_are_independent(self):
        """
        Column attention operates independently on each column.
        Perturbing a value at column i must NOT change the output at
        column j != i.
        """
        B, R, L, D = 1, 3, 5, 32
        x = torch.randn(B, R, L, D)
        out_orig = self.attn(x)

        x_perturbed = x.clone()
        x_perturbed[:, :, 2, :] += torch.randn(B, R, D)
        out_pert = self.attn(x_perturbed)

        # Columns 0, 1, 3, 4 must be unchanged.
        other_cols = torch.tensor([0, 1, 3, 4])
        diff = (out_orig[:, :, other_cols] - out_pert[:, :, other_cols]).abs().max()
        self.assertLess(diff.item(), 1e-5)

    def test_padded_rows_do_not_leak_info(self):
        """
        A row that is padding at column i must not influence the output
        of valid rows at column i.
        """
        B, R, L, D = 1, 3, 4, 32
        x = torch.randn(B, R, L, D)
        mask = torch.ones(B, R, L, dtype=torch.bool)
        mask[:, 2, :] = False  # row 2 is padding everywhere

        out_orig = self.attn(x, attention_mask=mask)

        # Perturb the padded row; valid rows' outputs must stay the same.
        x_pert = x.clone()
        x_pert[:, 2, :, :] += torch.randn(B, L, D)
        out_pert = self.attn(x_pert, attention_mask=mask)

        diff_valid = (out_orig[:, :2] - out_pert[:, :2]).abs().max()
        self.assertLess(diff_valid.item(), 1e-5)


# --------------------------------------------------------------------- #
# Test Group 5: Full backbone behavior                                  #
# --------------------------------------------------------------------- #
class TestFullBackbone(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.backbone = MSATransformerBackbone(
            num_rows=3, vocab_size=7, max_len=30,
            d_model=64, n_layers=2, n_heads=4, dropout=0.0,
        )
        self.backbone.eval()

    def test_padding_tokens_inferred_from_input(self):
        """When mask=None, padding is inferred as (x != padding_idx)."""
        x = torch.randint(1, 7, (2, 3, 20))  # no padding
        x[:, :, 15:] = 0  # simulate padding
        # Should run without raising and produce valid shape.
        out = self.backbone(x, mask=None)
        self.assertEqual(out.shape, (2, 3, 20, 64))
        self.assertTrue(torch.isfinite(out).all())

    def test_explicit_mask_overrides_inference(self):
        x = torch.randint(1, 7, (2, 3, 20))
        # Manually declare that last 5 positions are padding, even though
        # the tokens are not the padding index.
        mask = torch.ones(2, 3, 20, dtype=torch.bool)
        mask[:, :, 15:] = False
        out = self.backbone(x, mask=mask)
        self.assertTrue(torch.isfinite(out).all())

    def test_output_is_finite(self):
        x = torch.randint(0, 7, (4, 3, 30))
        out = self.backbone(x)
        self.assertTrue(torch.isfinite(out).all())

    def test_parameter_count_reasonable(self):
        """A sanity check that we're in the expected param-count range."""
        total = sum(p.numel() for p in self.backbone.parameters())
        # With d_model=64, 2 layers, n_heads=4, d_ff=256:
        # should be roughly in the range [0.1M, 0.5M].
        self.assertGreater(total, 50_000)
        self.assertLess(total, 1_000_000)


# --------------------------------------------------------------------- #
# Test Group 6: Gradient flow                                           #
# --------------------------------------------------------------------- #
class TestGradientFlow(unittest.TestCase):

    def test_backward_produces_finite_grads_everywhere(self):
        backbone = MSATransformerBackbone(
            num_rows=3, vocab_size=7, max_len=30,
            d_model=32, n_layers=2, n_heads=4, dropout=0.0,
        )
        x = torch.randint(0, 7, (2, 3, 20))
        out = backbone(x)
        loss = out.sum()
        loss.backward()

        for name, p in backbone.named_parameters():
            self.assertIsNotNone(p.grad, f"No grad for {name}")
            self.assertTrue(
                torch.isfinite(p.grad).all(),
                f"Non-finite grad in {name}"
            )

    def test_some_grads_are_nonzero(self):
        """
        Sanity: at least some parameters should receive a non-zero
        gradient. If all grads were zero, the network would be broken.
        """
        backbone = MSATransformerBackbone(
            num_rows=3, vocab_size=7, max_len=30,
            d_model=32, n_layers=2, n_heads=4, dropout=0.0,
        )
        x = torch.randint(0, 7, (2, 3, 20))
        loss = backbone(x).sum()
        loss.backward()

        nonzero_count = sum(
            1 for p in backbone.parameters()
            if p.grad is not None and p.grad.abs().sum() > 0
        )
        total_count = sum(1 for _ in backbone.parameters())
        # At least 80% of parameters should have non-zero gradient.
        self.assertGreater(nonzero_count / total_count, 0.8)


# --------------------------------------------------------------------- #
# Test Group 7: Integration with ppo_grpo interface                     #
# --------------------------------------------------------------------- #
class TestInterfaceIntegration(unittest.TestCase):
    """
    Smoke test that the backbone is actually usable with the existing
    ppo_grpo actor/adapter stack. We don't run training, we just build
    the full chain and call forward.
    """

    def test_backbone_plugs_into_actor_and_adapter(self):
        # Import here to avoid forcing the dependency at module level.
        from ppo_grpo.agent.actor.mlp import MSA_Actor
        from nf_grpo.agent.output_adapter.categorical import (
            CategoricalGapAdapter
        )

        backbone = MSATransformerBackbone(
            num_rows=3, vocab_size=7, max_len=30,
            d_model=32, n_layers=1, n_heads=4, dropout=0.0,
        )
        adapter = CategoricalGapAdapter(max_gaps=5)
        actor = MSA_Actor(backbone, adapter)
        actor.eval()

        x = torch.randint(0, 7, (2, 3, 20))
        mask = x != 0

        dist = actor.get_distribution(x, mask=mask)
        self.assertIsInstance(dist, torch.distributions.Categorical)

        actions = actor.get_action(x, mask=mask, deterministic=False)
        self.assertEqual(tuple(actions.shape), (2, 3, 20))
        self.assertGreaterEqual(actions.min().item(), 0)
        self.assertLessEqual(actions.max().item(), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)