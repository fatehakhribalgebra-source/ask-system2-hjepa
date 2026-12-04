"""Kitchen H-JEPA, the levels above world_model.py (4 Dec 2026).

  level 1  frozen DINOv2 latent (1024) + world_model.py            5 env steps ahead (0.4 s)
  level 2  own latent (head on the DINOv2 latent) + own predictor  K = 10 env steps ahead (0.8 s)
  level 3  the same                                                K = 20 env steps ahead (1.6 s)
Same module and loss as the PointMaze levels (train_levels.Level): pred + lam * floor + beta * slowness, no stop-gradient. The K actions
of one step go through 10 numbers (the predictor's action embedding): that is the macro-action a planner can search over.
  --floor sliced   SVReg as in PointMaze (collapsed on V-JEPA kitchen features on 1 Dec)
  --floor top64    std >= 1 on the 64 largest directions only (best trade-off on 1 Dec)
Trained on the training demonstrations without the held-out combinations, no labels.

Test on demonstrations never trained on, "known" (dev, known combinations) and "new" (the 4 newdev combinations; newtest is untouched):
  content   does the latent still show the objects? (linear readout fitted on TRAINING rows with object labels, only to measure)
  geometry  PR = effective number of directions (near 1 = collapsed), rho = latent distance against true state distance
  predict   K steps ahead: squared error / that of 'nothing changes', with the recorded and with another moment's actions
  events    objects that get done inside the K steps: seen done in the true / imagined / imagined-with-wrong-actions latent
  level 1   the same events when level 1 is rolled K / 5 times instead (--wm <tag>, read with its own linear readout)

python experiments/kitchen/levels.py --K 20 --floor top64 --lam 1 --wm vit_ho
-> checkpoints/kitchen/level_<name>.pt, results/kitchen/levels/<name>.json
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

from experiments.kitchen.kitchen_world import TASKS, done_tasks
from experiments.kitchen.steer import CHUNK, ROOT
from experiments.kitchen.world_model import Data, imagine, load_wm
from experiments.pointmaze_ts.train_levels import Level
from system2.safe_runtime import apply_limits
from system2.slow_svreg import cost_to_goal_rho, participation_ratio, ridge_r2, slowness, spectral_floor, svreg


class KitchenLevel(Level):
    def __init__(self, K=20, D=384, win=6, lam=1.0, beta=1.0, floor="top64", in_dim=1024):
        super().__init__(act_dim=K * 9, D=D, hist=win, lam=lam, beta=beta, in_dim=in_dim)
        self.K, self.floor = K, floor
        self.register_buffer("zs", torch.ones(1))

    def encode(self, x):
        return self.head(x / self.zs)

    def loss(self, x, a):
        """x (B, win + 1, 1024), a (B, win, K * 9)"""
        z = self.encode(x); zh = self.pred(z[:, :-1], a); pred = (zh - z[:, 1:]).pow(2).sum(-1).mean(); f = z.reshape(-1, self.D)
        reg = svreg(f) if self.floor == "sliced" else spectral_floor(f, top=int(self.floor[3:]))
        slow = slowness(z[..., -self.k_slow:]) if self.beta > 0 else z.new_zeros(())
        return pred + self.lam * reg + self.beta * slow, torch.stack([pred.detach(), reg.detach(), slow.detach()])


def load_level(name, device="cuda"):
    st = torch.load(ROOT / "checkpoints" / "kitchen" / f"level_{name}.pt", map_location="cpu", weights_only=False)
    m = KitchenLevel(**st["net"]); m.load_state_dict({k: v.float() for k, v in st["model"].items()})
    return m.to(device).eval().requires_grad_(False)


def macro(D, i, K):
    """the K recorded actions from rows i on, as one vector"""
    return D.A[i[:, None] + torch.arange(K, device=D.dv)].flatten(1)


def linear_readout(X, Y, steps=3000):
    """seven yes/no answers, linear in the latent; X (N, D), Y (N, 7) on the GPU"""
    mu, sd = X.mean(0), X.std(0) + 1e-4; f = nn.Linear(X.shape[1], Y.shape[1]).to(X.device); opt = torch.optim.AdamW(f.parameters(), 3e-3, weight_decay=1e-3)
    with torch.enable_grad():
        for _ in range(steps):
            i = torch.randint(0, len(X), (2048,), device=X.device); loss = nn.functional.binary_cross_entropy_with_logits(f((X[i] - mu) / sd), Y[i]); opt.zero_grad(); loss.backward(); opt.step()
    return lambda x: (f((x - mu) / sd) > 0).cpu().numpy()


@torch.no_grad()
def evaluate(m, D, wm=None, seed=0):
    m.eval(); rng = np.random.default_rng(seed); K = m.K; names = list(TASKS); d = done_tasks(D.M["obs"]); L = np.stack([d[k] for k in names], 1)
    S = np.concatenate([D.M["obs"][:, :9], D.M["obs"][:, 18:39]], 1); parts = dict(arm=slice(0, 7), gripper=slice(7, 9), objects=slice(9, 30))   # joints | object positions
    enc = lambda r: torch.cat([m.encode(D.Z[torch.as_tensor(r[a:a + 8192], device=D.dv)]) for a in range(0, len(r), 8192)])
    raw = lambda r: D.Z[torch.as_tensor(r, device=D.dv)]
    tr = np.flatnonzero((D.sp[D.ep] == "train") & (D.combo[D.ep] == "base")); y = torch.as_tensor(L[tr], device=D.dv).float()
    see, see_raw = linear_readout(enc(tr), y), linear_readout(raw(tr), y); fit = rng.choice(tr, 15000, replace=False); res = {}
    for name, mask in (("known", (D.sp[D.ep] == "dev") & (D.combo[D.ep] == "base")), ("new", D.combo[D.ep] == "newdev")):
        r = np.flatnonzero(mask)[::3]; R = {}
        for tag, f, s in (("level", enc, see), ("dinov2", raw, see_raw)):
            z = f(r); p = s(z); zn = z.cpu().numpy(); r2 = ridge_r2(f(fit).cpu().numpy(), S[fit], zn, S[r]); v = S[r].std(0) > 1e-2      # leave out positions that never move here
            R[tag] = dict(objects_all_right=round(float((p == L[r]).all(1).mean()), 3), objects_each={k: round(float((p[:, j] == L[r, j]).mean()), 3) for j, k in enumerate(names)},
                          r2={k: round(float(r2[c][v[c]].mean()), 3) for k, c in parts.items()}, PR=round(participation_ratio(zn), 1), rho=round(cost_to_goal_rho(zn, S[r]), 3))
        i = np.flatnonzero(mask & (np.arange(len(D.ep)) + K <= D.end))[::2]; j = rng.permutation(i); x, w = torch.as_tensor(i, device=D.dv), torch.as_tensor(j, device=D.dv)
        z0, z1 = enc(i), enc(i + K); own, wrong = ((torch.cat([m.pred(a[:, None], b[:, None])[:, 0] for a, b in zip(z0.split(4096), macro(D, c, K).split(4096))])) for c in (x, w))
        base = (z0 - z1).pow(2).sum(); R["predict"] = dict(n=len(i), own=round(float((own - z1).pow(2).sum() / base), 3), wrong_actions=round(float((wrong - z1).pow(2).sum() / base), 3))
        new = ~L[i] & L[i + K]; quiet = ~L[i] & ~np.stack([L[i + s] for s in range(0, K + 1, 5)]).any(0) & ~L[i + K]
        table = lambda P: dict(events=round(float(P[new].mean()), 3), false_alarm=round(float(P[quiet].mean()), 4))
        R["events"] = dict(n=int(new.sum()), real=table(see(z1)), imagined=table(see(own)), wrong_actions=table(see(wrong)), nothing_changes=table(see(z0)))
        if wm is not None:
            H = K // CHUNK; a, b = imagine(wm, D, i, H), imagine(wm, D, i, H, j); t = raw(i + K)
            R["level1_rolled"] = dict(error=round(float((a - t).pow(2).sum() / (raw(i) - t).pow(2).sum()), 3), real=table(see_raw(t)), imagined=table(see_raw(a)), wrong_actions=table(see_raw(b)))
        res[name] = R
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=20, help="env steps per step of this level")
    ap.add_argument("--win", type=int, default=0, help="steps of this level in one training window (default 6, fewer when K > 26)")
    ap.add_argument("--D", type=int, default=384)
    ap.add_argument("--floor", default="top64")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=-1, help="weight of the slowness; default 1 / lam as in Slow SVReg, 0 = plain SVReg")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wm", default="", help="level 1 to compare with, e.g. vit_ho")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(); apply_limits(); torch.manual_seed(a.seed); np.random.seed(a.seed); dv = torch.device("cuda"); t0 = time.time()
    win = a.win or max(2, min(6, 160 // a.K)); beta = 1 / a.lam if a.beta < 0 else a.beta; name = f"K{a.K}_{a.floor}_lam{a.lam:g}_b{beta:.2g}_s{a.seed}{a.tag}"
    D = Data(dv); tr = (D.sp[D.ep] == "train") & (D.combo[D.ep] == "base"); rows = torch.as_tensor(np.flatnonzero(tr & (np.arange(len(D.ep)) + win * a.K <= D.end)), device=dv)
    net = dict(K=a.K, D=a.D, win=win, lam=a.lam, beta=beta, floor=a.floor); m = KitchenLevel(**net).to(dv); m.zs.copy_(D.Z[rows].std().view(1))
    print(f"[{name}] {len(rows)} training windows of {win} x {a.K} env steps, {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters", flush=True)
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps))))
    off = a.K * torch.arange(win + 1, device=dv); ar = torch.arange(win * a.K, device=dv); acc = torch.zeros(3, device=dv); every = max(1, a.steps // 10); hist = []
    for s in range(1, a.steps + 1):
        i = rows[torch.randint(0, len(rows), (a.batch,), device=dv)]
        loss, p = m.loss(D.Z[i[:, None] + off].float(), D.A[i[:, None] + ar].reshape(a.batch, win, a.K * 9))
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); acc += p
        if s % every == 0:
            H = dict(step=s, **{k: round(v, 4) for k, v in zip(("pred", "floor", "slow"), (acc / every).tolist())}); acc.zero_(); hist.append(H); print(H, f"{time.time() - t0:.0f}s", flush=True)
    torch.save(dict(model={k: v.half().cpu() for k, v in m.state_dict().items()}, net=net, args=vars(a)), ROOT / "checkpoints" / "kitchen" / f"level_{name}.pt")
    res = evaluate(m, D, load_wm(a.wm) if a.wm else None); o = ROOT / "results" / "kitchen" / "levels"; o.mkdir(parents=True, exist_ok=True)
    (o / f"{name}.json").write_text(json.dumps(dict(args=vars(a), net=net, wall_s=round(time.time() - t0), history=hist, test=res), indent=1))
    for k, R in res.items():
        for x in R:
            print(f"RESULT {name} {k} {x}: {R[x]}", flush=True)


if __name__ == "__main__":
    main()
