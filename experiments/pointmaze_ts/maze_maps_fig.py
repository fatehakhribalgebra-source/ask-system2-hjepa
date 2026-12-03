"""What does each latent think the maze looks like, in mazes it was not trained on? (3 Dec 2026)

Figure 1 (distance_maps.png): colour = distance to one goal (star), true way round the walls vs latent distance, as ranks.
  Under each panel: how often always moving to the nearby state (<= 1 unit of way) that looks closest reaches the goal,
  over ALL goals in that maze and starts more than 3 units of way away. Offline, no planner.
Figure 2 (latent_layouts.png): the states placed where the latent puts them (first two principal axes), neighbours in the
  maze joined by a line, colour = real position. A good map looks like the maze, unfolded.
Nothing is adapted: the lab latent and the fast level only know 'original'; the many-maze model saw 2,000 other mazes.

python experiments/pointmaze_ts/maze_maps_fig.py -> results/pointmaze_ts/many_mazes/{distance_maps,latent_layouts}.png, maze_maps.json
"""
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from experiments.pointmaze_ts.eval_s2 import load_head
from experiments.pointmaze_ts.train_many import DATA, Frames, encode
from experiments.pointmaze_ts.ts_world import ROOT, World

H = 0.1                                                             # way_length lives in a script without a main guard
src = (Path(__file__).parent / "geometry_unseen.py").read_text(encoding="utf8")
exec(next(ast.get_source_segment(src, n) for n in ast.parse(src).body if getattr(n, "name", "") == "way_length"))

W = World(); te = Frames("test", W); dv = W.device; W.wm.eval()
names = [str(n) for n in te.names]; walls = np.load(DATA / "test.npz")["walls"]
rand = [m for m, n in enumerate(names) if n not in ("original", "closed", "shortcut", "new")]
show = [names.index("original"), names.index("closed"), names.index("new"), rand[0], rand[1]]
title = ["original (trained here)", "one corridor closed", "new maze", "random maze 1", "random maze 2"]
eps = te.maze.cpu().numpy()
g, _ = load_head("fast_K1_D384_lam30")


def states(m):
    e = np.flatnonzero(eps == m).repeat(20); t = np.tile(np.arange(20), len(e) // 20)
    return e, t


def latents(m):
    e, t = states(m)
    return encode(W.wm, te, torch.as_tensor(e, device=dv), torch.as_tensor(t, device=dv)).cpu().numpy()


every = list(range(len(names)))
lab = {m: latents(m) for m in every}
Z = {"lab latent (base code)": lab, "fast level": {m: np.asarray(g(lab[m])) for m in every}}
st = torch.load(ROOT / "checkpoints" / "ts_many" / "long_f05.pt", map_location="cpu", weights_only=False)
W.wm.encoder.projector.load_state_dict({k: v.float() for k, v in st["model"]["projector"].items()})
Z["many-maze model (100,000 steps)"] = {m: latents(m) for m in every}


def dist(V):
    V = V.astype(float); q = (V ** 2).sum(1)
    return np.sqrt(np.maximum(q[:, None] + q[None] - 2 * V @ V.T, 0))


def downhill(D, way, reach=1.0):
    n = len(D); nxt = np.empty((n, n), int)
    for a in range(n):
        c = np.flatnonzero(way[a] <= reach); nxt[a] = c[D[c].argmin(0)]
    cur = np.repeat(np.arange(n)[:, None], n, 1); goal = np.arange(n)[None].repeat(n, 0)
    for _ in range(40):
        cur = nxt[cur, goal]
    far = np.isfinite(way) & (way > 3)
    return float((way[cur, goal] < 0.5)[far].mean())


P, WAY, score = {}, {}, {}
for m in every:
    e, t = states(m); P[m] = te.S[e, t, :2].astype(float); WAY[m] = way_length(walls[m], P[m])
    score[m] = {k: downhill(dist(v[m]), WAY[m]) for k, v in Z.items()}
    line = np.linalg.norm(P[m][:, None] - P[m][None], axis=-1)
    score[m]["straight line"] = downhill(line, WAY[m])
res = {names[m]: score[m] for m in every if m not in rand}
res["random (40 mazes), mean"] = {k: float(np.mean([score[m][k] for m in rand])) for k in score[0]}
res["shown as random maze 1, 2"] = [names[rand[0]], names[rand[1]]]


def draw_walls(ax, w):
    for x, y in np.argwhere(w):
        ax.add_patch(Rectangle((x - 0.7, y - 0.7), 1, 1, color="#3d4451", lw=0, zorder=3))
    ax.set_xlim(-0.7, 7.3); ax.set_ylim(-0.7, 7.3); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


rank = lambda d: d.argsort().argsort() / (len(d) - 1)
ax1 = np.arange(-0.7, 7.3, 0.08); GX = np.stack(np.meshgrid(ax1, ax1, indexing="ij"), -1)
rows = ["true way round the walls", *Z]
fig, A = plt.subplots(len(rows), len(show), figsize=(3 * len(show), 3.35 * len(rows)), dpi=100)
for j, m in enumerate(show):
    p, way = P[m], WAY[m]; line = np.linalg.norm(p[:, None] - p[None], axis=-1)
    goal = int(((way > 1.5 * line) & (way > 2) & np.isfinite(way)).sum(0).argmax())           # the goal with most detours
    near = cKDTree(p).query(GX.reshape(-1, 2))[1]
    for i, r in enumerate(rows):
        d = way[:, goal] if i == 0 else dist(Z[r][m])[:, goal]
        a = A[i, j]; a.imshow(rank(d)[near].reshape(len(ax1), -1).T, origin="lower", extent=(-0.7, 7.3, -0.7, 7.3), cmap="viridis_r", vmin=0, vmax=1)
        draw_walls(a, walls[m]); a.plot(*p[goal], "*", ms=17, color="#ff4d4d", mec="white", zorder=5)
        if i == 0:
            a.set_title(title[j], fontsize=12)
        else:
            a.set_xlabel(f"downhill reaches the goal: {100 * score[m][r]:.0f}%", fontsize=10)
        if j == 0:
            a.set_ylabel(r, fontsize=11)
fig.suptitle("Distance to the goal (star): yellow = near, dark = far", fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.98)); out = ROOT / "results" / "pointmaze_ts" / "many_mazes"
fig.savefig(out / "distance_maps.png"); plt.close(fig)

rows = ["the real maze", *Z]
fig, A = plt.subplots(len(rows), len(show), figsize=(3 * len(show), 3.2 * len(rows)), dpi=100)
for j, m in enumerate(show):
    p = P[m]; c = (p - p.min(0)) / np.ptp(p, axis=0); col = np.stack([c[:, 0], 0.25 + 0.4 * c[:, 1], 1 - c[:, 1]], 1).clip(0, 1)
    I, J = np.nonzero(np.triu(WAY[m] < 0.45, 1))
    for i, r in enumerate(rows):
        a = A[i, j]
        if i == 0:
            q = p; draw_walls(a, walls[m]); a.set_title(title[j], fontsize=12)
        else:
            v = Z[r][m].astype(float); v = v - v.mean(0); q = v @ np.linalg.svd(v, full_matrices=False)[2][:2].T
            kept = q.var(0).sum() / v.var(0).sum(); a.set_xlabel(f"2 axes show {100 * kept:.0f}% of the spread", fontsize=10)
            a.set_xticks([]); a.set_yticks([])
        a.plot(np.stack([q[I, 0], q[J, 0]]), np.stack([q[I, 1], q[J, 1]]), color="#888", lw=0.25, alpha=0.35, zorder=1)
        a.scatter(*q.T, c=col, s=7, zorder=4)
        if j == 0:
            a.set_ylabel(r, fontsize=11)
fig.suptitle("Where each latent puts the states of a maze (same colour = same real position)", fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(out / "latent_layouts.png"); plt.close(fig)
(out / "maze_maps.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
