# Copied from experiments/pointmaze_ts/play_world.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Many real mazes at once, seen and steered by the many-maze JEPA (4 Dec 2026).

  Body    one ball per maze in the real simulator: pictures, steps of 5 env steps, true positions (only for marking results)
  Jepa    pictures -> tokens, dreams, and MPC by gradient descent as the lab's GDPlanner (horizon 5, Adam, lr 0.1), but the picture is encoded once and not again in
          every one of the optimiser's steps
python experiments/pointmaze_ts/play_world.py -> steering test in the 40 unseen mazes, results/pointmaze_ts/explore/steer.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mujoco
import numpy as np
import torch

from experiments.pointmaze_ts.many_mazes import Sim
from experiments.pointmaze_ts.ts_world import ROOT

DIRS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)], float)
MID, HOP = -0.2, 0.17                                                   # corridor middle relative to the cell number | push-and-brake that moves one cell


class Body:
    def __init__(self, walls, starts, sim=None):
        """walls (n, 8, 8), starts (n, 4): x, y, vx, vy"""
        self.S, self.w, self.x = sim or Sim(), np.asarray(walls), np.array(starts, float)

    def picture(self, k, xy=None):
        self.S.set_maze(self.w[k]); return self.S.image(self.x[k, :2] if xy is None else xy)

    def pictures(self, ks):
        return np.stack([self.picture(k) for k in ks])

    def step(self, k, acts):
        """acts (5, 2) raw"""
        self.S.set_maze(self.w[k]); self.x[k] = self.S.rollout(self.x[k], acts)[-1]


class Jepa:
    def __init__(self, tag="long_f05"):
        from experiments.pointmaze_ts.eval_s2 import load_many
        from experiments.pointmaze_ts.ts_world import World
        self.W = W = World(); self.wm, self.dv = W.wm, W.device
        if tag:
            load_many(W, tag)
        self.wm.requires_grad_(False); f = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.dv).flatten(); p = W.pre; self.pm, self.ps, self.am, self.as_ = f(p.proprio_mean), f(p.proprio_std), f(p.action_mean)[:2], f(p.action_std)[:2]
        self.cut = self.wm.proprio_dim + self.wm.action_dim

    @torch.no_grad()
    def see(self, pics, states):
        """(n, 224, 224, 3) uint8, (n, 4) -> tokens (n, 1, 1, dim), action slot empty"""
        v = (torch.as_tensor(np.ascontiguousarray(pics), device=self.dv).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5; s = (torch.as_tensor(np.asarray(states, np.float32), device=self.dv) - self.pm) / self.ps
        return torch.cat([self.wm.encode(dict(visual=a[:, None], proprio=b[:, None]), torch.zeros(len(a), 1, 10, device=self.dv)) for a, b in zip(v.split(128), s.split(128))]).float()

    def vis(self, z):
        return z[:, -1, 0, :-self.cut]

    def roll(self, z, u):
        """z (n, t, 1, dim), u (n, T, 10) normalised -> visual latents after each of the T steps (n, T, 384), and the history"""
        h, o = z, []
        for t in range(u.shape[1]):
            last = self.wm.replace_actions_from_z(h[:, -1:].clone(), u[:, t:t + 1]); h = torch.cat([h[:, :-1], last], 1)[:, -self.wm.num_hist:]; n = self.wm.predict(h)[:, -1:]; h = torch.cat([h, n], 1)[:, -self.wm.num_hist:]; o.append(self.vis(h))
        return torch.stack(o, 1), h

    def norm(self, a):
        """raw actions (..., 5, 2) -> (..., 10)"""
        return ((a - self.am) / self.as_).flatten(-2)

    def hop(self, d):
        """push and brake: one cell in direction d (n, 2), 4 model steps"""
        a = HOP * torch.as_tensor(np.asarray(d, np.float32), device=self.dv); a = torch.stack([a, a, -a, -a], 1); return self.norm(a[:, :, None].expand(-1, -1, 5, -1))

    def steer(self, z, target, memo=None, steps=100, lr=0.1, horizon=5, mode="last"):
        """tokens now (n, 1, 1, dim), target visual latents (n, 384) -> raw actions of the next 5 env steps (n, 5, 2), plan for a warm start"""
        zero = self.norm(torch.zeros(5, 2, device=self.dv)); u = zero.expand(len(z), horizon, -1).clone()
        if memo is not None:
            u[:, :memo.shape[1]] = memo
        u.requires_grad_(True); o = torch.optim.Adam([u], lr)
        for _ in range(steps):
            v, _h = self.roll(z, u); e = (v - target[:, None]).pow(2).mean(-1); loss = (e[:, -1] if mode == "last" else e.mean(1)).sum(); o.zero_grad(); loss.backward(); o.step()
        u = u.detach(); return (u[:, 0].unflatten(-1, (5, 2)) * self.as_ + self.am).cpu().numpy(), u[:, 1:]


def main():
    from experiments.pointmaze_ts.dream_maps import DATA
    te = np.load(DATA / "test.npz"); ti = [i for i, n in enumerate(te["names"]) if str(n).startswith("rand")]; rng = np.random.default_rng(0); J = []

    def ways(w, c):
        D, q = {tuple(c): 0}, [tuple(c)]
        for x in q:
            for d in DIRS.astype(int):
                n = (x[0] + d[0], x[1] + d[1])
                if not w[n] and n not in D:
                    D[n] = D[x] + 1; q.append(n)
        return D
    for i in ti:
        w = te["walls"][i]; F = np.argwhere(~w)
        for c in F[rng.permutation(len(F))[:4]]:
            D = ways(w, c); n1, n3 = ([x for x in D if D[x] == k] for k in (1, 3))
            if n1 and n3:
                a = n1[rng.integers(len(n1))]; J += [dict(m=i, c=c, g=a, kind="1 move, seen"), dict(m=i, c=c, g=a, kind="1 move, dreamt"), dict(m=i, c=c, g=n3[rng.integers(len(n3))], kind="3 moves, seen")]
    sim = Sim(); W = [te["walls"][j["m"]] for j in J]; start = np.array([np.r_[j["c"] + MID, 0, 0] for j in J]); goal = np.array([np.r_[np.array(j["g"]) + MID, 0, 0] for j in J]); B = Body(W, start, sim); n = len(J); kinds = np.array([j["kind"] for j in J]); N = Jepa(); gp = np.stack([B.picture(k, goal[k, :2]) for k in range(n)])
    assert gp.std() > 5, "black frames"
    Z0 = N.see(B.pictures(range(n)), B.x); T = N.vis(N.see(gp, goal)).clone(); dr = np.flatnonzero(kinds == "1 move, dreamt")
    with torch.no_grad():
        T[dr] = N.roll(Z0[dr], N.hop(np.array([np.array(J[k]["g"]) - J[k]["c"] for k in dr])))[0][:, -1]
    res = {}
    for mode, steps in (("last", 100), ("last", 30), ("all", 100), ("all", 30)):
        B.x = start.copy(); memo, first, t0 = None, np.full(n, -1), time.time(); best = np.full(n, 9.0)
        for it in range(16):
            z = N.see(B.pictures(range(n)), B.x); a, memo = N.steer(z, T, memo, steps=steps, mode=mode)
            for k in range(n):
                B.step(k, a[k])
            e = np.abs(B.x[:, :2] - goal[:, :2]).max(1); best = np.minimum(best, e); first = np.where((first < 0) & (e < 0.5), it + 1, first)
        key = f"{mode}, {steps} steps"; res[key] = dict(seconds_per_move=round((time.time() - t0) / 16, 2), tasks=n)
        for kd in dict.fromkeys(kinds):
            q = kinds == kd; lim = 8 if kd.startswith("1") else 16; ok = (first[q] > 0) & (first[q] <= lim); res[key][kd] = dict(n=int(q.sum()), reached=round(float(ok.mean()), 3), within=lim, median_moves=float(np.median(first[q][ok])), there_at_the_end=round(float((e[q] < 0.5).mean()), 3))
        print("RESULT", key, json.dumps(res[key]), flush=True)
    (ROOT / "results" / "pointmaze_ts" / "explore" / "steer.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
