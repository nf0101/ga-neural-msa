"""
Diagnostic: run a single SSW training step on a tiny batch and measure.

Use this to figure out if SSW is dead-slow on your machine or just
stuck on compilation. Interrupt the main training first.
"""
import time
import torch
import config as project_config

from nf_grpo.agent.backbone.msa_transformer import MSATransformerBackbone
from nf_grpo.ssw.aggregator import MSAPairwiseAggregator
from nf_grpo.trainer.ssw_trainer import SSWConfig, SSWTrainer


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# Tiny backbone + aggregator.
backbone = MSATransformerBackbone(
    vocab_size=project_config.VOCAB_SIZE + 1,
    num_rows=project_config.AGENT_WINDOW_ROW,
    max_len=project_config.AGENT_WINDOW_COLUMN + 16,
    d_model=128, n_layers=3, n_heads=4, d_ff=512,
    dropout=0.0, padding_idx=project_config.PADDING_TOKEN,
)
aggregator = MSAPairwiseAggregator(d_in=128, d_proj=128)
trainer = SSWTrainer(
    backbone=backbone, aggregator=aggregator,
    config=SSWConfig(lr=1e-4, tau_start=3.0, tau_end=0.3),
    device=device,
)
trainer.set_epoch(0, max_epoch=30)

# Fake batch of size 4 (tiny).
print("Starting step 1 (batch=4, shape 4x3x30)...")
state = torch.randint(1, 5, (4, 3, 30), device=device)
t0 = time.time()
metrics = trainer.train_step(state)
dt1 = time.time() - t0
print(f"  Step 1 took {dt1:.2f}s (includes first-time compilation)")
print(f"  Loss: {metrics['loss']:.4f}, tau: {metrics['tau']}")

# Step 2 — more representative
print("\nStep 2 (same size)...")
t0 = time.time()
metrics = trainer.train_step(state)
dt2 = time.time() - t0
print(f"  Step 2 took {dt2:.2f}s")

# Step 3 with batch=16 (what the real training uses)
print("\nStep 3 (batch=16)...")
state16 = torch.randint(1, 5, (16, 3, 30), device=device)
t0 = time.time()
metrics = trainer.train_step(state16)
dt3 = time.time() - t0
print(f"  Step 3 (batch=16) took {dt3:.2f}s")

# Extrapolate
n_batches_per_epoch = 1250
print(f"\nExtrapolation: 1 epoch ({n_batches_per_epoch} batches of 16) would take ~{dt3 * n_batches_per_epoch:.0f}s = {dt3 * n_batches_per_epoch / 60:.1f} min")