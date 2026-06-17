"""Quick inspection of a GRPO checkpoint to find the right keys."""
import sys
import torch

if len(sys.argv) < 2:
    print("Usage: python inspect_ckpt.py <path_to_ckpt>")
    sys.exit(1)

ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(f"Top-level type: {type(ckpt).__name__}")
if isinstance(ckpt, dict):
    print(f"Top-level keys: {list(ckpt.keys())}")
    for k, v in ckpt.items():
        if isinstance(v, dict):
            print(f"  {k!r}: dict with keys (first 10): {list(v.keys())[:10]}")
            print(f"      total {len(v)} keys")
        elif hasattr(v, 'shape'):
            print(f"  {k!r}: tensor shape={tuple(v.shape)}")
        else:
            print(f"  {k!r}: {type(v).__name__} = {repr(v)[:80]}")