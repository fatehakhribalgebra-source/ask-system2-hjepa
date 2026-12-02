"""Offline diagnostics of the place graph on the released model's train-split latents (no planner, no env).
python experiments/pointmaze_ts/analyze_pg.py -> results/pointmaze_ts/s2/analyze_pg.json
  - latent sanity: correlation of latent distance with xy distance
  - per config: K, place purity vs the true maze cell (xy used for diagnosis only), distinct exits per place
    (test of B), route found from 300 dev starts to dev goals, route-end distance to goal (xy)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from experiments.pointmaze_ts.eval_s2 import LADDER, ROOT, load_map_data
from system2.place_graph import PlaceGraph

Z, S, EP, is_dev = load_map_data()
rng = np.random.default_rng(0)
i = rng.choice(len(Z), 4000, replace=False); j = rng.choice(len(Z), 4000, replace=False)
dz = np.linalg.norm(Z[i] - Z[j], axis=1); dx = np.linalg.norm(S[i, :2] - S[j, :2], axis=1)
out = {"latent_xy_corr": float(np.corrcoef(dz, dx)[0, 1]), "n_train": int((~is_dev).sum()), "n_dev": int(is_dev.sum())}
print(out, flush=True)
cell = np.floor(S[:, :2] + 0.5).astype(int)                         # maze cell of every latent
cell_id = cell[:, 0] * 100 + cell[:, 1]
dev = np.flatnonzero(is_dev)
pairs = [(rng.choice(dev), rng.choice(dev)) for _ in range(300)]
for name, kw in LADDER.items():
    if kw.get("rho") or kw.get("hold") == "posterior":
        continue                                                    # D and F only act online
    t0 = time.time()
    pg = PlaceGraph(seed=0, **kw).fit(Z[~is_dev], EP[~is_dev], Z_dev=Z[is_dev], EP_dev=EP[is_dev])
    lab = pg.labels
    cid = cell_id[~is_dev]
    purity = np.mean([np.bincount(np.unique(cid[lab == g], return_inverse=True)[1]).max() / (lab == g).sum()
                      for g in range(pg.K) if (lab == g).any()])
    n = pg.n0.copy(); np.fill_diagonal(n, 0)
    exits = (n > 0).sum(1)
    if kw["planner"] == "bfs":
        thr = (pg.n0 > pg.n0.max(1, keepdims=True) / 16); np.fill_diagonal(thr, False)
        kept = thr.sum(1)
    else:
        kept = exits
    found, end_d = 0, []
    for a, b in pairs:
        s = int(pg.posterior(Z[a]).argmax()); goals = pg.goal_places(Z[b])
        r = pg._route(s, goals)
        if r is not None:
            found += 1
            end = S[np.flatnonzero(~is_dev)[pg.ex_idx[r[-1]]], :2]   # ex_idx indexes the train subset
            end_d.append(float(np.linalg.norm(end - S[b, :2])))
    res = dict(K=int(pg.K), purity=round(float(purity), 3), exits_mean=round(float(exits.mean()), 2),
               exits_kept_by_planner=round(float(kept.mean()), 2), route_found=found / len(pairs),
               route_end_dist_median=round(float(np.median(end_d)), 3) if end_d else None,
               merge_curve=pg.merge_curve, fit_s=round(time.time() - t0, 1))
    out[name] = res
    print(name, res, flush=True)
(ROOT / "results" / "pointmaze_ts" / "s2").mkdir(parents=True, exist_ok=True)
(ROOT / "results" / "pointmaze_ts" / "s2" / "analyze_pg.json").write_text(json.dumps(out, indent=1, default=str))
