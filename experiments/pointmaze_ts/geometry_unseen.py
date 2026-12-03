"""Does latent distance still mean 'how far is the way there' in mazes the level was never trained on? (3 Dec 2026)

Per maze of many_mazes/test.npz: 400 rendered states, all pairs, Spearman rank correlation of latent distance with the
length of the shortest way round the walls (0.1 grid, 8 neighbours, room for the ball). 'straight' = straight-line
distance, what a latent that knows only positions and no walls would score. 'detour' = only pairs whose way round is at
least 1.5 x the straight line: there only a latent that knows the walls can score well.
python experiments/pointmaze_ts/geometry_unseen.py -> results/pointmaze_ts/many_mazes/geometry_unseen.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

from experiments.pointmaze_ts.eval_s2 import load_head
from experiments.pointmaze_ts.train_many import DATA, Frames, encode
from experiments.pointmaze_ts.ts_world import ROOT, World

H = 0.1


def way_length(w, P):
    """shortest way between all pairs of points P (N, 2) in maze w; qpos frame: wall (x, y) is centred on (x-0.2, y-0.2)."""
    ax = np.arange(0.3, 6.5, H); n = len(ax); X = np.stack(np.meshgrid(ax, ax, indexing="ij"), -1).reshape(-1, 2)
    W = np.argwhere(w) - 0.2
    free = ~(np.abs(X[:, None] - W[None]).max(-1) < 0.58).any(1)
    id_ = np.arange(n * n).reshape(n, n); I, J, V = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = id_[:n - dx, max(0, -dy):n - max(0, dy)]; b = id_[dx:, max(0, dy):n - max(0, -dy)]
        ok = free[a] & free[b]; I.append(a[ok]); J.append(b[ok]); V.append(np.full(ok.sum(), H * np.hypot(dx, dy)))
    G = coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n * n, n * n)).tocsr()
    f = np.flatnonzero(free); near = f[((P[:, None] - X[f][None]) ** 2).sum(-1).argmin(1)]
    return dijkstra(G, directed=False, indices=near)[:, near]


W = World(); te = Frames("test", W); dv = W.device
g, _ = load_head("fast_K1_D384_lam30")
M, per = len(te.names), len(te.S) // len(te.names)
rng = np.random.default_rng(0)
pick = [rng.choice(per * 20, 400, replace=False) for _ in range(M)]
e = torch.as_tensor(np.concatenate([m * per + p // 20 for m, p in enumerate(pick)]), device=dv)
t = torch.as_tensor(np.concatenate([p % 20 for p in pick]), device=dv)
W.wm.eval()
lab = encode(W.wm, te, e, t).cpu().numpy()
L = {"lab latent": lab, "fast level": g(lab)}
tag = "short_f05"
st = torch.load(DATA / "runs" / tag / "ckpt.pt", map_location="cpu", weights_only=False)
W.wm.encoder.projector.load_state_dict(st["model"]["projector"])
L[f"many-maze model ({tag}, 10 min)"] = encode(W.wm, te, e, t).cpu().numpy()
pos = te.S[e.cpu().numpy(), t.cpu().numpy(), :2]
iu = np.triu_indices(400, 1); R = {}
for m, name in enumerate(te.names):
    s = slice(400 * m, 400 * (m + 1)); P = pos[s]
    way = way_length(np.load(DATA / "test.npz")["walls"][m], P)[iu]
    line = np.linalg.norm(P[:, None] - P[None], axis=-1)[iu]
    ok = np.isfinite(way) & (line > 0.3); far = ok & (way > 1.5 * line)
    grp = name if name in ("original", "closed", "shortcut", "new") else "random (40 mazes)"
    for k, v in {"straight": P, **{k: z[s] for k, z in L.items()}}.items():
        d = torch.cdist(torch.as_tensor(v, dtype=torch.float64)[None], torch.as_tensor(v, dtype=torch.float64)[None])[0].numpy()[iu]
        R.setdefault(grp, {}).setdefault(k, []).append((spearmanr(d[ok], way[ok])[0], spearmanr(d[far], way[far])[0], far.sum() / ok.sum()))
out = {a: {k: dict(zip(("all", "detour", "detour_share"), np.mean(v, 0).round(2).tolist())) for k, v in b.items()} for a, b in R.items()}
(ROOT / "results" / "pointmaze_ts" / "many_mazes" / "geometry_unseen.json").write_text(json.dumps(out, indent=1))
for a, b in out.items():
    print("GEO", a, flush=True)
    for k, v in b.items():
        print(f"GEO    {k:36s} {v}", flush=True)
