"""Rerun the closed-corridor logic test of level 2 (experiments/pointmaze_ts/closed_test.py) with the paths recorded.
Same tasks, seeds, map recipe and saved rule weights. Writes only next to this file."""
import json
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "C:/hjepa")
import numpy as np

from experiments.pointmaze_ts import closed_test as ct
from system2.level2 import NAMES, Level2
from system2.place_graph import PlaceGraph

LIVES, TASKS, BUDGET = int(sys.argv[1]), 10, 60
saved = json.loads(Path("C:/hjepa/results/pointmaze_ts/level2/closed_test_oracle.json").read_text())
weights = np.array([saved["rule"][n] for n in NAMES])
t0 = time.time()
Z, S, EP, dv = ct.load_map_data()
pg = PlaceGraph(seed=0, **ct.LADDER["pg_BAC"]).fit(Z[~dv], EP[~dv], Z_dev=Z[dv], EP_dev=EP[dv])
xy = S[~dv][:, :2]; ex = xy[pg.ex_idx].astype(float); body = ct.Body(pg, xy, pg.labels)
free = [tuple(c) for c in np.argwhere(~ct.CLOSED)]
pairs = [(p, q, ct.cell_dist(ct.CLOSED, p)[q] - ct.cell_dist(ct.ORIG, p)[q]) for p in free for q in free]
pairs = [(np.array(p, float), np.array(q, float)) for p, q, e in pairs if 0 < e < np.inf]
E = np.argwhere(np.isfinite(pg.edge_cost()) & ~np.eye(pg.K, dtype=bool))
cut = np.array([ct.blocked(ex[i], ex[j], ct.CLOSED & ~ct.ORIG) for i, j in E])
C = E[cut]
print(f"map {pg.K} places, {len(pairs)} pairs (saved {saved['pairs']}), {len(C)} blocked connections, {time.time() - t0:.0f}s", flush=True)


def life(ag, tasks, rng):                                           # closed_test.life, keeping the path and the beliefs
    body.sim.set_maze(ct.CLOSED); ag.new_world(); out = []
    for a, b in tasks:
        st = np.r_[a + rng.uniform(-0.25, 0.25, 2), 0, 0]; goal = b + rng.uniform(-0.25, 0.25, 2)
        ag.new_task({body.place(goal)}); ok, path, tg, bel = False, [st[:2].copy()], [], []
        for t in range(1, BUDGET + 1):
            tgt = ag.step(body.place(st[:2])); target = goal if tgt is None else ex[tgt]
            tg.append(target); bel.append(ag.p_open()[C[:, 0], C[:, 1]].astype(np.float32))
            for _ in range(5):                                      # = Body.move
                u = np.clip(1.04 * (target - st[:2]) - 0.42 * st[2:], -1, 1)
                st = body.sim.rollout(st, u[None])[-1]; path.append(st[:2].copy())
            if np.linalg.norm(st[:2] - goal) < 0.5:
                ok = True; break
        out.append(dict(ok=ok, steps=t, goal=goal, path=np.array(path), target=np.array(tg), bel=np.array(bel)))
    return out


R = {}
for b in ("fixed", "counts", "learned"):
    r = np.random.default_rng(1); R[b] = []
    for _ in range(LIVES):
        T = [pairs[i] for i in r.integers(len(pairs), size=TASKS)]
        R[b].append(life(Level2(pg, b, weights), T, np.random.default_rng(int(r.integers(1 << 31)))))
    ok = np.array([[t["ok"] for t in l] for l in R[b]])
    print(b, "now  ", ok.mean(0).round(2).tolist(), "\n", b, "saved", saved["results"][f"closed/{b}"]["success_by_task"], f"{time.time() - t0:.0f}s", flush=True)
pickle.dump(dict(R=R, seg=ex[C], closed=ct.CLOSED, orig=ct.ORIG), open(HERE / "adaptive_record.pkl", "wb"))
n = np.array([sum(t["ok"] for t in l) for l in R["learned"]])
print("solved per life, trust rule:", n.tolist(), "median", np.median(n))
