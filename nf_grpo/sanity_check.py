# smoke_ssw.py (da mettere in E:\Progetti\GA-DPAMSA\)
import torch
from nf_grpo.ssw.soft_sw import soft_nw_score, SoftNW

# Test 1: score base
sim = torch.randn(1, 30, 30, requires_grad=True) * 0.5
score = soft_nw_score(sim, tau=1.0, gap_open=4.0, gap_extend=1.0)
print(f"[1] Soft NW score: {score.item():+.3f}")

# Test 2: backprop
score.sum().backward()
print(f"[2] Gradient mean magnitude: {sim.grad.abs().mean().item():.4f}")

# Test 3: annealing module
m = SoftNW(tau_init=3.0)
sim2 = torch.randn(2, 30, 30)
print(f"[3] Score at tau=3.0: {m(sim2).tolist()}")
m.set_tau(0.5)
print(f"[4] Score at tau=0.5: {m(sim2).tolist()}")

# Test 4: lower tau = tighter alignment
print("\nAnnealing effect (lower tau -> lower soft score, closer to hard):")
for tau in [3.0, 1.0, 0.5, 0.1]:
    s = soft_nw_score(sim2, tau=tau).mean().item()
    print(f"  tau={tau}: mean score = {s:+.3f}")