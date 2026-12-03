"""Interactive 3D view of the place graphs System 2 plans on (PointMaze-medium, train split only, as eval_s2.py).

python experiments/pointmaze_ts/map3d.py -> results/pointmaze_ts/maps3d/place_graphs_3d.html (one file, works offline)

Maps:    the place graph before (+B+A, 256 places) and after merging (+B+A+C) on the lab's latent, and the merged one on
         the trained fast and slow level latents (slow: every 4th model step, as eval_s2 --map-level).
Layouts: latent  first three principal components of the latent, each place at the mean of its member states
         route   3D classical MDS of the planner's own travel cost between places: near = cheap to reach
         maze    the place's real xy in the maze, height = planner cost to the chosen goal
Edges and costs are the planner's: -log P(j|i) + lam * dwell, only moves seen in the data. Click = goal, shift+click =
start; the route is recomputed in the page with the same Dijkstra rule (single goal place).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.sparse.csgraph import shortest_path

from experiments.pointmaze_ts.eval_s2 import LADDER, ROOT, load_head, load_map_data
from system2.place_graph import PlaceGraph

MAPS = [
    ("Lab latent, 256 places (before merging)", "pg_BA", "lab"),
    ("Lab latent, merged (the 82 % planner)", "pg_BAC", "lab"),
    ("Fast level, merged", "pg_BAC", "fast_K1_D384_lam30"),
    ("Slow level, merged", "pg_BAC", "slow_K4_D384_lam30"),
]


def unit(X):
    X = X - (X.max(0) + X.min(0)) / 2
    return X / np.abs(X).max()


def main():
    from env.pointmaze import MEDIUM_MAZE      # through their package: importing maze_model_mj3 directly is circular
    Z, S, EP, is_dev = load_map_data()
    out = []
    for title, cfg, level in MAPS:
        g, every = (lambda z: np.asarray(z, np.float32)), 1
        if level != "lab":
            g, every = load_head(level)
        T = (EP == EP[0]).sum()
        keep = np.flatnonzero((np.arange(len(Z)) % T) % every == 0)
        z, s, ep, dv = g(Z[keep]), S[keep], EP[keep], is_dev[keep]
        pg = PlaceGraph(seed=0, **LADDER[cfg]).fit(z[~dv], ep[~dv], Z_dev=z[dv], EP_dev=ep[dv])
        ztr, xytr = z[~dv], s[~dv][:, :2]
        n = np.bincount(pg.labels, minlength=pg.K).astype(float)
        ok = n > 0
        mean = lambda X: np.stack([np.bincount(pg.labels, weights=X[:, d], minlength=pg.K) for d in range(X.shape[1])], 1) / np.maximum(n, 1)[:, None]
        # latent layout
        mu = ztr.mean(0)
        ev, V = np.linalg.eigh(np.cov((ztr - mu).T))
        ev, V = ev[::-1], V[:, ::-1]
        lat = mean((ztr - mu) @ V[:, :3])
        # route layout
        C = pg.edge_cost()
        W = np.where(np.isfinite(C), C, 0)                                       # csgraph: 0 = no edge
        D = shortest_path(W, method="D", directed=True)
        Ds = np.minimum(D, D.T)
        reach = float(np.isfinite(D).mean())
        Ds = np.where(np.isfinite(Ds), Ds, Ds[np.isfinite(Ds)].max())
        B = -0.5 * (Ds ** 2 - (Ds ** 2).mean(0) - (Ds ** 2).mean(1)[:, None] + (Ds ** 2).mean())
        w, U = np.linalg.eigh(B)
        route = U[:, ::-1][:, :3] * np.sqrt(np.maximum(w[::-1][:3], 0))
        xy, ex = mean(xytr), xytr[pg.ex_idx]                                      # mean and the real exemplar
        spread = np.sqrt(np.bincount(pg.labels, weights=((xytr - xy[pg.labels]) ** 2).sum(1), minlength=pg.K) / np.maximum(n, 1))
        # how well straight-line closeness in each layout tells travel cost (Spearman over place pairs)
        from scipy.stats import spearmanr
        iu = np.triu_indices(pg.K, 1)
        pd = lambda X: np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))[iu]
        i, j = np.nonzero(np.isfinite(C))
        m = dict(title=title, K=int(pg.K), var3=round(float(ev[:3].sum() / ev.sum()), 3), reach=round(reach, 4),
                 rho_latent=round(float(spearmanr(pd(lat), Ds[iu])[0]), 2), rho_route=round(float(spearmanr(pd(route), Ds[iu])[0]), 2),
                 rho_maze=round(float(spearmanr(pd(ex), Ds[iu])[0]), 2), spread=round(float(np.median(spread[ok])), 2),
                 n_edges=int(len(i)), tick=every,
                 lat=unit(lat).round(4).tolist(), route=unit(route).round(4).tolist(), xy=ex.round(3).tolist(),
                 tau=pg.tau_d.round(2).tolist(), n=n.astype(int).tolist(), spr=spread.round(2).tolist(),
                 edges=[[int(a), int(b), round(float(C[a, b]), 3), int(pg.n0[a, b])] for a, b in zip(i, j)])
        print({k: v for k, v in m.items() if not isinstance(v, list)}, flush=True)
        out.append(m)
    d = ROOT / "results" / "pointmaze_ts" / "maps3d"; d.mkdir(parents=True, exist_ok=True)
    html = (Path(__file__).with_name("map3d_template.html")).read_text(encoding="utf-8")
    data = json.dumps(dict(maze=MEDIUM_MAZE.split("\\"), maps=out), separators=(",", ":"))
    (d / "place_graphs_3d.html").write_text(html.replace("/*DATA*/null", data), encoding="utf-8")
    (d / "stats.json").write_text(json.dumps([{k: v for k, v in m.items() if not isinstance(v, list)} for m in out], indent=1))
    print("->", d / "place_graphs_3d.html")


if __name__ == "__main__":
    main()
