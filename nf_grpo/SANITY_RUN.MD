# Sanity run guide for `nf_grpo`

Practical guide for running the training script the first time and
diagnosing common failure modes.

## Installation into your project

Copy the new files into the existing `nf_grpo/` package:

```bash
# Utils
cp checkpointing.py         nf_grpo/utils/checkpointing.py

# Entry point
cp train_nf_grpo.py         nf_grpo/train_nf_grpo.py

# Tests
cp test_training_integration.py  nf_grpo/tests/test_training_integration.py
```

No new sub-directories.

## Quick smoke check (before any real training)

Run the unit + integration test suite to validate the pipeline:

```bash
python -m unittest discover -s nf_grpo/tests -v
```

Expect 90+ tests passing, one skipped for CUDA. If anything fails,
**do not proceed to training** — the failure will cascade.

## First sanity run on real data

```bash
python -m nf_grpo.train_nf_grpo \
    --max-epoch 5 \
    --batch-size 8 \
    --group-size 4 \
    --grpo-epochs 1 \
    --n-layers 2 \
    --no-tensorboard
```

Rationale for the flags:
* `--max-epoch 5`: catches learning signal without waiting long;
* `--batch-size 8`, `--group-size 4`: cheap on CPU, prints more often;
* `--grpo-epochs 1`: one inner epoch keeps logs clean;
* `--n-layers 2`: halves backbone cost compared to the default;
* `--no-tensorboard`: console-only, easier to spot oddities.

Runtime target: **under 10 minutes on CPU** for a 3x30 dataset with
~1000 sub-boards. If it takes much longer, either the dataset is larger
than expected or there is a performance pathology (CPU kernel fallback,
unnecessary .cpu() calls, etc.).

## What "OK" looks like

Expect the per-epoch log to look roughly like this:

```
[12:05:14] INFO Epoch   1/5  [ 34.1s | 125 batches]  loss=+0.8234  policy=+0.7121  kl=+0.0000  reward=-54.32  clip_frac=0.003  approx_kl=0.0001
[12:05:48] INFO Epoch   2/5  [ 33.9s | 125 batches]  loss=+0.6541  policy=+0.5298  kl=+0.0012  reward=-48.11  clip_frac=0.018  approx_kl=0.0034
[12:06:21] INFO Epoch   3/5  [ 33.2s | 125 batches]  loss=+0.5217  policy=+0.3981  kl=+0.0041  reward=-42.88  clip_frac=0.051  approx_kl=0.0088
[12:06:55] INFO Epoch   4/5  [ 33.4s | 125 batches]  loss=+0.4189  policy=+0.2834  kl=+0.0089  reward=-38.91  clip_frac=0.072  approx_kl=0.0141
[12:07:29] INFO Epoch   5/5  [ 33.0s | 125 batches]  loss=+0.3382  policy=+0.2018  kl=+0.0127  reward=-35.42  clip_frac=0.084  approx_kl=0.0198
```

The numbers above are illustrative, not ground truth. The **pattern** is
what matters:

1. **`reward` trending upward** (less negative over epochs). Even a few
   percent of improvement is a positive signal at this scale. If reward
   is flat or decreases monotonically, something is broken.
2. **`kl` small and growing slowly** (<0.05 at epoch 5). A sudden jump
   to >0.5 suggests the reference update frequency is too low and the
   policy has drifted.
3. **`clip_fraction` below ~0.2**. If clip fraction is 0.5+, the
   updates are too aggressive; reduce the learning rate.
4. **`approx_kl` between 1e-4 and 0.1**. Outside this range, either the
   policy is not learning (too low) or is diverging (too high).

## Warning signs and their causes

| Symptom | Likely cause | Fix |
|---|---|---|
| All `reward` values identical per epoch | Dataset loader is yielding the same batch, or sanitize=False | Verify `preprocessor(batch, sanitize=True)` and that dataloader shuffles |
| `loss=nan` from epoch 1 | Gradient explosion, usually from a numerical bug | Reduce `lr` to 1e-5, check `clip-higher` is NOT active (should not be in canonical) |
| `kl` explodes to >1.0 mid-training | Reference policy is too stale, or `kl_coef` is too low | Lower `--ref-update-freq` to 100, or raise `--kl-coef` to 0.05 |
| `clip_fraction` above 0.5 | Updates are huge, ratios are far from 1 | Halve the learning rate; inspect gradient norms in TB |
| `avg_reward` oscillates wildly | Small `group_size`, high variance in advantage | Raise `--group-size` to 8 or 16 |
| Reward climbs, then flatlines early | Policy collapsed (entropy -> 0) | Raise `--entropy-coef` to 0.01, consider `GRPOTrainerDAPO` (step 6) |
| Out of memory | Too many rollouts in flight | Reduce `--batch-size` and/or `--group-size`, or `--n-layers` |

## Confirming a real learning signal

After the sanity run, check the last-epoch reward vs the first-epoch
reward. A healthy pipeline on the 3x30 dataset shows SP reward
improvement of **at least 10%** over 5 epochs, even with group-size 4.
If improvement is <5%, increase to 20 epochs; if still <5%, the issue
is algorithmic and should be investigated before scaling up.

## Resuming from a checkpoint

```bash
python -m nf_grpo.train_nf_grpo \
    --resume ./weights/nf_grpo/checkpoint_ep5_NF_GRPO.pt \
    --max-epoch 20
```

The script restores the actor, the optimizer state, the reference
policy, and (by default) the PyTorch RNG state, so training picks up
bit-identical from epoch 6 onward. If you pass `--resume` with an
incompatible `--group-size` or other algorithmic flag, the script will
stop with a clear `ValueError`.

## When to move on from the sanity run

Proceed to full-scale training (step 7) only after:

1. All 90+ unit+integration tests pass.
2. A 5-epoch sanity run shows monotonic reward improvement.
3. `approx_kl` stays in [1e-4, 1e-1], `clip_fraction` stays <0.2.
4. A resume from mid-run produces the same trajectory (launch the
   script twice with a crash at epoch 2, compare epoch-5 metrics).

If all four are green, the pipeline is production-ready and the next
step is either (a) full training on 3x30 to reproduce GA-DPAMSA
baseline numbers, or (b) extending the trainer with DAPO fixes
(step 6 of the plan).