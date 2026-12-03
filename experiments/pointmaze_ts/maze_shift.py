"""What breaks when the maze changes: where the model thinks it is, what it predicts, or only the map?
No planning. Run once per maze (one GL context per process):

python experiments/pointmaze_ts/maze_shift.py --maze original|closed|shortcut|new -> results/pointmaze_ts/maze_shift/<maze>.json

  where   latent of a rendered state -> xy by a ridge readout fitted on the ORIGINAL maze's train latents, and the place
          the 192-place graph assigns (distance from the place's real exemplar to the true position)
  predict 5 model steps (25 env steps) of dataset actions from starts near the changed cell (or anywhere), predicted
          latent -> xy, against the real physics of this maze. For starts where the change matters (the real end points in
          this maze and in the original differ by > 0.5): is the prediction nearer the new truth or the old one?
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from experiments.pointmaze_ts.mazes import CHANGED_CELL, MAZES, set_maze, spec

ap = argparse.ArgumentParser()
ap.add_argument("--maze", choices=list(MAZES), default="original")
ap.add_argument("--near", choices=list(CHANGED_CELL), default="", help="original maze: use the starts of this change")
ap.add_argument("--n", type=int, default=1500)
a = ap.parse_args()
set_maze(a.maze)

import torch

from experiments.pointmaze_ts.eval_s2 import LADDER, ROOT, load_map_data
from experiments.pointmaze_ts.ts_world import World
from system2.place_graph import PlaceGraph

W = World()
Env = type(W.env)
assert W.env.str_maze_spec == spec(a.maze), "maze override not active"
Z, S, EP, dv = load_map_data()
# ridge readout latent -> xy, original maze
mu = Z.mean(0); X = np.c_[Z - mu, np.ones(len(Z))].astype(np.float64)
w = np.linalg.solve(X.T @ X + 1e-2 * np.eye(X.shape[1]), X.T @ S[:, :2])
read = lambda z: np.c_[z - mu, np.ones(len(z))] @ w
pg = PlaceGraph(seed=0, **LADDER["pg_BAC"]).fit(Z[~dv], EP[~dv], Z_dev=Z[dv], EP_dev=EP[dv])
ex = S[~dv][pg.ex_idx, :2]

rng = np.random.default_rng(0)
grid = np.array([list(r) for r in MAZES[a.maze]])
free = np.argwhere(grid != "#")


def sample(cells, n):
    c = cells[rng.integers(len(cells), size=n)]
    return np.c_[c + rng.uniform(-0.25, 0.25, (n, 2)), rng.uniform(-3, 3, (n, 2))]


res = dict(maze=a.maze)
# ------------------------------------------------------------------ where am I
st = sample(free, a.n)
z = W.encode_states(st)
err = np.linalg.norm(read(z) - st[:, :2], axis=1)
pl = np.array([pg.posterior(x).argmax() for x in z])
perr = np.linalg.norm(ex[pl] - st[:, :2], axis=1)
q = lambda v: [round(float(x), 3) for x in np.percentile(v, [50, 90])]
res["where"] = dict(readout_err_p50_p90=q(err), place_err_p50_p90=q(perr), place_wrong_over_0p75=round(float((perr > 0.75).mean()), 3))

# ------------------------------------------------------------------ what happens next
key = a.near or (a.maze if a.maze in CHANGED_CELL else "")
orig_free = np.array([list(r) for r in MAZES["original"]]) != "#"
both = np.argwhere((grid != "#") & orig_free)                        # cells free in this maze and in the original
cells = both
if key:
    d = np.abs(both - np.array(CHANGED_CELL[key])).sum(1)
    cells = both[(d > 0) & (d <= 1)]
st = sample(cells, a.n)
A = W.actions_raw.reshape(len(W.actions_raw), -1, 2)
e, t = rng.integers(len(A), size=a.n), rng.integers(A.shape[1] - 25, size=a.n)
act = np.stack([A[i, j:j + 25] for i, j in zip(e, t)])
if key:                                                              # push towards the changed cell, so the change matters
    to = np.array(CHANGED_CELL[key]) - st[:, :2]
    act[:, :] = np.clip(0.5 * act + 0.8 * (to / np.linalg.norm(to, axis=1, keepdims=True))[:, None], -1, 1)


def physics(maze):
    env = Env(maze_spec=spec(maze))                                  # never rendered
    out = np.empty((a.n, 2))
    for k in range(a.n):
        env.set_state(st[k, :2], st[k, 2:])
        for u in act[k]:
            env.step(u)
        out[k] = env.data.qpos[:2]
    return out


new, old = physics(a.maze), physics("original")
m, s = np.asarray(W.pre.action_mean, np.float32), np.asarray(W.pre.action_std, np.float32)
u = torch.as_tensor(((act - m) / s).reshape(a.n, 5, 10), dtype=torch.float32)
pred = []
with torch.no_grad():
    for i in range(0, a.n, 100):
        fr = W.render_states(st[i:i + 100])
        o = W.pre.transform_obs({"visual": fr[:, None], "proprio": st[i:i + 100, None].astype(np.float32)})
        zz, _ = W.wm.rollout(obs_0={k: v.to(W.device) for k, v in o.items()}, act=u[i:i + 100].to(W.device))
        v = zz["visual"][:, -1]
        pred.append(v.reshape(len(v), -1).float().cpu().numpy())
p = read(np.concatenate(pred))
e_new, e_old = np.linalg.norm(p - new, axis=1), np.linalg.norm(p - old, axis=1)
moved = np.linalg.norm(new - st[:, :2], axis=1)
diff = np.linalg.norm(new - old, axis=1) > 0.5
res["predict"] = dict(starts=key or "anywhere", err_p50_p90=q(e_new), real_move_p50=round(float(np.median(moved)), 2),
                      change_matters=int(diff.sum()))
if diff.any():
    res["predict"] |= dict(when_it_matters=dict(err_to_new_truth_p50=q(e_new[diff])[0], err_to_old_truth_p50=q(e_old[diff])[0],
                                                nearer_new_truth=round(float((e_new[diff] < e_old[diff]).mean()), 3)))
out = ROOT / "results" / "pointmaze_ts" / "maze_shift"; out.mkdir(parents=True, exist_ok=True)
(out / f"{a.maze}{'_near_' + a.near if a.near else ''}.json").write_text(json.dumps(res, indent=1))
import imageio.v2 as imageio
if not a.near:
    imageio.imwrite(out / f"{a.maze}_camera.png", W.render_states(np.array([[1.0, 1.0, 0, 0]]))[0])
print("RESULT", json.dumps(res), flush=True)
