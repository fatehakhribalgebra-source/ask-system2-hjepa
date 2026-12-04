"""Can places be told apart from the picture alone? (4 Dec 2026)

From the middle (+-0.15) of every free cell the ball really hops to the 4 sides (push and brake, 4 model steps) and the JEPA dreams the same hop.
Learned from the agent's own hops in 100 TRAINING mazes, without positions: in the latent (length of a vector = its 'distance')
  move    real hops fall in two groups, 'went somewhere' and 'did not'; the border is the valley between them (2-means on the latent distance)
  rule    dreamt distance, spread over 4 dreams -> P(went somewhere)
  same    two pictures show the same place if their distance is below `share` x the usual length of a successful hop
Marked on the 40 unseen mazes with the true cells:
  move right / dream right   the two above against the true walls
  known place recognised     after a hop into a cell seen before (another picture of it): is the nearest known picture that cell, and below the border?
  new place recognised       the same with that cell taken out of the memory: is every known picture beyond the border?
  dreamt landing             the same two questions for the DREAMT landing: does the agent know beforehand where a side leads?
python experiments/pointmaze_ts/places_check.py -> results/pointmaze_ts/explore/places.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from experiments.pointmaze_ts.dream_maps import DATA, feats, fit_rule
from experiments.pointmaze_ts.many_mazes import Sim
from experiments.pointmaze_ts.play_world import DIRS, HOP, MID, ROOT, Body, Jepa

tr, te = np.load(DATA / "train.npz"), np.load(DATA / "test.npz"); ti = [i for i, n in enumerate(te["names"]) if str(n).startswith("rand")]; rng = np.random.default_rng(0); sim, N = Sim(), Jepa()
A = [np.repeat(np.clip(HOP * np.array([d, d, -d, -d]), -1, 1), 5, 0) for d in DIRS]; Hp = N.hop(DIRS)


def maze(w):
    """one maze: latents of two pictures of every cell, of the 4 real landings and of the 4 dreamt ones (4 dreams each)"""
    C = np.argwhere(~w); n = len(C); s = np.c_[C + MID + rng.uniform(-0.15, 0.15, (n, 2)), np.zeros((n, 2))]; m = np.c_[C + MID + rng.uniform(-0.15, 0.15, (n, 2)), np.zeros((n, 2))]; sim.set_maze(w); L = np.array([[sim.rollout(x, a)[-1] for a in A] for x in s]).reshape(-1, 4)
    P = np.concatenate([s, m, L]); z = N.see(np.stack([sim.image(x[:2]) for x in P]), P); v = N.vis(z); zs, zm, zl = v[:n], v[n:2 * n], v[2 * n:].unflatten(0, (n, 4)); u = Hp[None, :, None].expand(n, -1, 4, -1, -1).flatten(0, 2); u = u + 0.15 * torch.randn_like(u)
    with torch.no_grad():
        d = torch.cat([N.roll(a, b)[0][:, -1] for a, b in zip(z[:n, None, None].expand(-1, 4, 4, -1, -1, -1).flatten(0, 2).split(1024), u.split(1024))]).unflatten(0, (n, 4, 4))
    e = L[:, :2].reshape(n, 4, 2); land = np.round(e - MID).astype(int); true = np.array([[not w[tuple((c + x).astype(int))] for x in DIRS] for c in C]); return dict(C=C, zs=zs.cpu().numpy(), zm=zm.cpu().numpy(), zl=zl.cpu().numpy(), zd=d.cpu().numpy(), open=true, land=land)


T, U = [maze(tr["walls"][i]) for i in range(900, 1000)], [maze(te["walls"][i]) for i in ti]; dist = lambda a, b: np.linalg.norm(a - b, axis=-1)
real = np.concatenate([dist(m["zl"], m["zs"][:, None]).ravel() for m in T]); lo, hi = np.percentile(real, [10, 90])
for _ in range(50):
    b = (lo + hi) / 2; lo, hi = real[real < b].mean(), real[real >= b].mean()
hop = float(np.median(real[real >= b])); ft = lambda m: [(None, x, s, 0) for x, s in zip((dist(m["zd"].mean(2), m["zs"][:, None]) / hop).ravel(), (m["zd"].std(2).mean(-1) * 20 / hop).ravel())]; w = fit_rule(np.concatenate([feats(ft(m)) for m in T])[:, :3], (real >= b).astype(float))
res = dict(learned=dict(border=round(float(b), 3), usual_hop=round(hop, 3), hops_that_moved=round(float((real >= b).mean()), 3), rule=w.round(2).tolist()), unseen={})
o = np.concatenate([m["open"].ravel() for m in U]); r = np.concatenate([dist(m["zl"], m["zs"][:, None]).ravel() for m in U]) >= b; l = np.concatenate([feats(ft(m))[:, :3] @ w for m in U]); sure = np.abs(l) > np.log(9)
res["unseen"].update(sides=len(o), move_right=round(float((r == o).mean()), 3), dream_right=round(float(((l > 0) == o).mean()), 3), dream_sure=round(float(sure.mean()), 3), dream_sure_wrong=round(float(((l > 0) != o)[sure].mean()), 4))
for name, key in (("after a real hop", "zl"), ("dreamt landing", "zd")):
    best = {}
    for share in (0.4, 0.5, 0.6, 0.7, 0.8):
        kn, ne, near = [], [], []
        for m in U:
            z = m[key] if key == "zl" else m[key].mean(2); D = np.linalg.norm(z[:, :, None] - m["zm"][None, None], axis=-1); idx = {tuple(c): i for i, c in enumerate(m["C"])}
            for i in range(len(m["C"])):
                for j in range(4):
                    if m["open"][i, j]:
                        g = idx[tuple((m["C"][i] + DIRS[j]).astype(int))]; q = D[i, j]; near.append(q.argmin() == g); kn.append(near[-1] and q[g] < share * hop); ne.append(np.delete(q, g).min() >= share * hop)
        best[share] = dict(nearest_is_right=round(float(np.mean(near)), 3), known_recognised=round(float(np.mean(kn)), 3), new_recognised=round(float(np.mean(ne)), 3))
    res["unseen"][name] = best
(ROOT / "results" / "pointmaze_ts" / "explore" / "places.json").write_text(json.dumps(res, indent=1)); print("RESULT", json.dumps(res, indent=1))
