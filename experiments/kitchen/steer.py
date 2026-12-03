"""Level 1 for the kitchen: a small network that steers the arm towards a target IMAGE (3 Dec 2026).

Input: latent of the current image, the 9 joint positions, latent of the target image. Output: the next 5 actions (0.4 s).
Trained on the training demonstrations only: take a moment t and a later moment t + h of the same demonstration, use the
image at t + h as the target and the recorded actions at t as the answer (hindsight goals). No task labels, no rewards.
  --hmax 50   targets up to 50 steps away: the steering under a map
  --hmax 0    targets anywhere up to the end of the demonstration: the fair steering for 'no map'
python experiments/kitchen/steer.py --tag near --hmax 50
-> checkpoints/kitchen/steer_<tag>.pt, results/kitchen/goals/steer_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from torch import nn

from system2.safe_runtime import apply_limits

ROOT = Path(__file__).resolve().parents[2]
CHUNK = 5


class Steer(nn.Module):
    def __init__(self, dz=1024, dq=9, width=1024, depth=3, drop=0.1):
        super().__init__()
        for k, n in (("zs", 1), ("qm", dq), ("qs", dq)):
            self.register_buffer(k, torch.ones(n))
        self.zin = nn.Sequential(nn.LayerNorm(dz), nn.Linear(dz, 512), nn.GELU())
        self.inp = nn.Linear(512 * 3 + dq, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width)) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, CHUNK * 9))

    def forward(self, z, q, zg):
        a, b = self.zin(z / self.zs), self.zin(zg / self.zs)
        x = self.inp(torch.cat([a, b, b - a, (q - self.qm) / self.qs], -1))
        for f in self.blocks:
            x = x + f(x)
        return self.out(x).unflatten(-1, (CHUNK, 9))


def load_steer(tag, device="cuda"):
    st = torch.load(ROOT / "checkpoints" / "kitchen" / f"steer_{tag}.pt", map_location="cpu", weights_only=False)
    m = Steer(**st["net"]); m.load_state_dict({k: v.float() for k, v in st["model"].items()})
    return m.to(device).eval().requires_grad_(False)


def load_data():
    d = ROOT / "data" / "kitchen" / "dino224"
    m = dict(np.load(d / "meta.npz")); return np.load(d / "z.npy", mmap_mode="r"), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--hmax", type=int, default=50)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--noise", type=float, default=0.0, help="noise on the latents (x their overall std) and on the joints (x 0.1 of their std) while training")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--holdout", action="store_true", help="leave out whole combinations of objects (kitchen_world.combo_split)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    apply_limits(); torch.manual_seed(a.seed); dv = torch.device("cuda"); t0 = time.time()
    Z, M = load_data()
    Z = torch.as_tensor(np.asarray(Z), device=dv); ep, t, sp = M["ep"], M["t"], M["split"]
    Q = torch.as_tensor(M["obs"][:, :9], device=dv); A = torch.as_tensor(M["act"], device=dv)
    last = torch.as_tensor(np.flatnonzero(np.r_[ep[1:] != ep[:-1], True])[ep], device=dv)    # row of the episode's final frame
    rows = {s: torch.as_tensor(np.flatnonzero((sp[ep] == s) & (t + CHUNK <= np.bincount(ep)[ep] - 1)), device=dv) for s in ("train", "dev")}
    if a.holdout:
        from experiments.kitchen.kitchen_world import combo_split
        c, D, T = combo_split(M); base = torch.as_tensor(c[ep] == "base", device=dv); rows = {k: r[base[r]] for k, r in rows.items()}
        print(f"held-out combinations: dev {D}  test {T}; {len(rows['train'])} training moments left", flush=True)
    net = dict(drop=a.drop, width=a.width); m = Steer(**net).to(dv)
    r = rows["train"]; m.zs.copy_(Z[r].std().view(1)); m.qm.copy_(Q[r].mean(0)); m.qs.copy_(Q[r].std(0) + 1e-3)
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps))))
    ar = torch.arange(CHUNK, device=dv)

    def batch(rows, n, gen=None):
        i = rows[torch.randint(0, len(rows), (n,), device=dv, generator=gen)]
        far = (last[i] - i) if a.hmax == 0 else (last[i] - i).clamp(max=a.hmax)
        h = 1 + (torch.rand(n, device=dv, generator=gen) * far).long().clamp(max=far - 1)
        return i, i + h, h

    def loss_of(i, g):
        z, q, zg = Z[i], Q[i], Z[g]
        if a.noise and m.training:
            z, zg, q = z + a.noise * m.zs * torch.randn_like(z), zg + a.noise * m.zs * torch.randn_like(zg), q + 0.1 * a.noise * m.qs * torch.randn_like(q)
        return nn.functional.smooth_l1_loss(m(z, q, zg), A[i[:, None] + ar], beta=0.1, reduction="none")
    hist = []; best = (1e9, None); acc = 0.0
    for s in range(1, a.steps + 1):
        i, g, _ = batch(rows["train"], a.batch)
        loss = loss_of(i, g).mean(); opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); acc += loss.detach()
        if s % 2000 == 0:
            m.eval(); G = torch.Generator(device=dv).manual_seed(1)
            with torch.no_grad():
                i, g, h = batch(rows["dev"], 16384, G); e = (m(Z[i], Q[i], Z[g]) - A[i[:, None] + ar]).abs().mean((1, 2))
                d = loss_of(i, g).mean().item()
            m.train(); H = dict(step=s, train=round(acc.item() / 2000, 4), dev=round(d, 4), dev_abs_err=round(e.mean().item(), 4)); acc = 0.0
            hist.append(H); print(H, f"{time.time() - t0:.0f}s", flush=True)
            if d < best[0]:
                best = (d, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, s)
    o = ROOT / "checkpoints" / "kitchen"; o.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model={k: v.half() for k, v in best[1].items()}, net=net, args=vars(a), step=best[2]), o / f"steer_{a.tag}.pt")
    torch.save(dict(model={k: v.half().cpu() for k, v in m.state_dict().items()}, net=net, args=vars(a), step=a.steps), o / f"steer_{a.tag}_last.pt")     # imitation often acts better than its held-out loss says
    base = A[rows["dev"]].abs().mean().item()
    (ROOT / "results" / "kitchen" / "goals" / f"steer_{a.tag}.json").write_text(json.dumps(dict(args=vars(a), best_step=best[2], best_dev=best[0], mean_abs_action=base, history=hist), indent=1))
    print(f"RESULT steer {a.tag}: best dev loss {best[0]:.4f} at step {best[2]}; mean |action| {base:.3f}", flush=True)


if __name__ == "__main__":
    main()
