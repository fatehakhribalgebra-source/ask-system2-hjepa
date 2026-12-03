"""Which slow-level map is usable? Offline, no planning. The merged slow map collapsed to 32 places (3 Dec).
python experiments/pointmaze_ts/slow_map_check.py -> results/pointmaze_ts/levels/slow_map_check.json
  share_max   fraction of states in the largest place       spread_max  RMS distance (maze units) inside the widest place
  rho_maze    rank correlation of travel cost with distance between places     hop_p50/p90  real length of a planned hop
  wall_hops   fraction of planned hops whose straight line passes a wall by more than 0.25 (0 is ideal; corners give a few)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr

from experiments.pointmaze_ts.eval_s2 import LADDER, ROOT, load_head, load_map_data
from experiments.pointmaze_ts.mazes import ORIGINAL
from system2.place_graph import PlaceGraph

wall = np.array([[c == "#" for c in r] for r in ORIGINAL])


def crosses(p, q):
    x = p + np.linspace(0, 1, 41)[:, None] * (q - p)
    c = np.clip(np.floor(x + 0.7).astype(int), 0, 7)                     # wall (w, h) is centred on (w - 0.2, h - 0.2)
    off = np.abs(x - (c - 0.2)).max(1)                                  # 0 = centre of the block, 0.5 = its edge
    return bool((wall[c[:, 0], c[:, 1]] & (off < 0.25)).any())


Z, S, EP, dv = load_map_data()
res = {}
for level, cfg, K0 in [("lab", "pg_BAC", 256), ("fast_K1_D384_lam30", "pg_BAC", 256), ("slow_K4_D384_lam30", "pg_BAC", 256),
                       ("slow_K4_D384_lam30", "pg_BA", 256), ("slow_K4_D384_lam30", "pg_BA", 128), ("slow_K4_D384_lam30", "pg_BA", 64)]:
    g, every = (lambda z: z, 1) if level == "lab" else load_head(level)
    keep = np.flatnonzero((np.arange(len(Z)) % (EP == EP[0]).sum()) % every == 0)
    z, s, ep, d = g(Z[keep]), S[keep], EP[keep], dv[keep]
    pg = PlaceGraph(seed=0, K0=K0, **LADDER[cfg]).fit(z[~d], ep[~d], Z_dev=z[d], EP_dev=ep[d])
    xy = s[~d][:, :2]; n = np.bincount(pg.labels, minlength=pg.K)
    mean = np.stack([np.bincount(pg.labels, weights=xy[:, i], minlength=pg.K) for i in (0, 1)], 1) / np.maximum(n, 1)[:, None]
    spread = np.sqrt(np.bincount(pg.labels, weights=((xy - mean[pg.labels]) ** 2).sum(1), minlength=pg.K) / np.maximum(n, 1))
    ex = xy[pg.ex_idx]; C = pg.edge_cost()
    D = shortest_path(np.where(np.isfinite(C), C, 0), method="D"); iu = np.triu_indices(pg.K, 1)
    dist = np.linalg.norm(ex[:, None] - ex[None], axis=-1)
    ok = np.isfinite(D[iu])
    hops, cross, rng = [], [], np.random.default_rng(0)
    for _ in range(400):
        a, b = rng.integers(pg.K, size=2)
        if a == b:
            continue
        dd, nx = pg._dijkstra_to(C, {b}); r = pg._unroll(a, dd, nx, {b})
        for i, j in zip(r or [], (r or [])[1:]):
            hops.append(dist[i, j]); cross.append(crosses(ex[i], ex[j]))
    res[f"{level.split('_')[0]} {cfg} K0={K0}"] = r = dict(
        K=int(pg.K), share_max=round(float(n.max() / n.sum()), 3), spread_max=round(float(spread.max()), 2), reach=round(float(np.isfinite(D).mean()), 3),
        rho_maze=round(float(spearmanr(D[iu][ok], dist[iu][ok])[0]), 2), hop_p50_p90=[round(float(x), 2) for x in np.percentile(hops, [50, 90])],
        wall_hops=round(float(np.mean(cross)), 3))
    print(f"{level.split('_')[0]} {cfg} K0={K0}", r, flush=True)
(ROOT / "results" / "pointmaze_ts" / "levels" / "slow_map_check.json").write_text(json.dumps(res, indent=1))
