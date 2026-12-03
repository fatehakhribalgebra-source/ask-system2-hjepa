"""Closed-maze test of level 2 (system2/level2.py), logic only: real physics and the real map, but the agent is TOLD its
position (its place = the place of the nearest training state) and moves with a simple controller instead of MPC-GD. So
it says whether the beliefs work when vision works, not whether the whole system does.

python experiments/pointmaze_ts/closed_test.py [--lives 60 --tasks 10 --train-mazes 300]
-> results/pointmaze_ts/level2/closed_test_oracle.json

A life = one agent in one maze with the ORIGINAL maze's map, --tasks tasks in a row, keeping what it learned. Tasks:
the shortest way in the original maze leads through the cell that is now walled (3, 3). Same tasks in three worlds:
Agents: the three beliefs of level2.py, and 'told' (the learned rule on a map without the blocked connections) as the ceiling.
  closed     that cell is a wall            original   nothing changed (the price of doubting a correct map)
The learned rule is fitted on lives in other mazes (30 % unchanged, 40 % with 1-3 changed cells, 30 % random), never one
where only that cell differs, and never the held-out mazes.
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.spatial import cKDTree

from experiments.pointmaze_ts.eval_s2 import LADDER, ROOT, load_map_data
from experiments.pointmaze_ts.many_mazes import Sim, connected, grid_of, held_out, key, random_maze
from experiments.pointmaze_ts.mazes import CHANGED_CELL, MAZES, ORIGINAL
from system2.level2 import NAMES, Level2, fit_rule
from system2.place_graph import PlaceGraph

ORIG, CLOSED, CELL = grid_of(ORIGINAL), grid_of(MAZES["closed"]), CHANGED_CELL["closed"]


def cell_dist(w, a):
    d = np.full(w.shape, np.inf); d[a] = 0; q = deque([a])
    while q:
        x, y = q.popleft()
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if not w[n] and not np.isfinite(d[n]):
                d[n] = d[x, y] + 1; q.append(n)
    return d


def blocked(p, q, w):
    """would the ball (radius 0.1) touch a wall block (half width 0.5) on the straight line p -> q? For the report and 'told'."""
    x = p + np.linspace(0, 1, 41)[:, None] * (q - p)
    c = np.clip(np.round(x + 0.2).astype(int), 0, 7)               # in qpos, wall (w, h) is centred on (w - 0.2, h - 0.2)
    return bool((w[c[:, 0], c[:, 1]] & (np.abs(x - (c - 0.2)).max(1) < 0.59)).any())


class Body:
    """physics + told position; 1 model step = 5 env steps towards a point"""

    def __init__(self, pg, xy, labels):
        self.sim, self.tree, self.lab = Sim(render=False), cKDTree(xy), labels

    def place(self, p):
        return int(self.lab[self.tree.query(p)[1]])

    def move(self, st, target):
        for _ in range(5):
            a = np.clip(1.04 * (target - st[:2]) - 0.42 * st[2:], -1, 1)
            st = self.sim.rollout(st, a[None])[-1]
        return st


def life(ag, body, w, tasks, ex, budget, rng):
    body.sim.set_maze(w); ag.new_world(); out = []
    for a, b in tasks:
        st = np.r_[a + rng.uniform(-0.25, 0.25, 2), 0, 0]; goal = b + rng.uniform(-0.25, 0.25, 2)
        ag.new_task({body.place(goal)}); n0, ok, t = len(ag.log), False, 0
        for t in range(1, budget + 1):
            tgt = ag.step(body.place(st[:2]))
            st = body.move(st, goal if tgt is None else ex[tgt])
            if np.linalg.norm(st[:2] - goal) < 0.5:
                ok = True; break
        new = ag.log[n0:]
        out.append(dict(ok=ok, steps=t, fails=sum(not l[1] for l in new),
                        wall_tries=sum((not l[1]) and blocked(ex[l[2]], ex[l[3]], w & ~ORIG) for l in new)))
    return out


def random_tasks(w, n, rng):
    free = [tuple(c) for c in np.argwhere(~w & ~ORIG)]; T = []
    while len(T) < n:
        a, b = (free[i] for i in rng.integers(len(free), size=2))
        if a != b and np.isfinite(cell_dist(w, a)[b]):
            T.append((np.array(a, float), np.array(b, float)))
    return T


def training_world(rng, bad):
    while True:
        u = rng.random()
        if u < 0.3:
            return ORIG
        if u < 0.7:
            w = ORIG.copy()
            for c in rng.choice(36, rng.integers(1, 4), replace=False):
                x, y = divmod(int(c), 6); w[x + 1, y + 1] ^= True
            if w[CELL]:                                             # an edit that walls the tested cell: not allowed
                continue
        else:
            w = random_maze(rng)
        if connected(w) and key(w) not in bad and (~w & ~ORIG).sum() > 4:
            return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lives", type=int, default=60)
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--train-mazes", type=int, default=300)
    ap.add_argument("--budget", type=int, default=60)
    a = ap.parse_args()
    t0 = time.time()
    Z, S, EP, dv = load_map_data()
    pg = PlaceGraph(seed=0, **LADDER["pg_BAC"]).fit(Z[~dv], EP[~dv], Z_dev=Z[dv], EP_dev=EP[dv])
    xy = S[~dv][:, :2]; ex = xy[pg.ex_idx].astype(float)
    body = Body(pg, xy, pg.labels)
    bad = {key(w) for w in held_out().values()}
    rng = np.random.default_rng(0)
    worlds = [training_world(rng, bad) for _ in range(a.train_mazes)]
    print(f"map {pg.K} places; {len(worlds)} training worlds, {sum(key(w) == key(ORIG) for w in worlds)} unchanged", flush=True)
    # the rule: round 1 on the outcomes of the 'counts' agent, round 2 adds those of the agent that uses the rule
    logs, w, fits = [], None, []
    for rnd, ag in enumerate([Level2(pg, "counts"), None]):
        ag = ag or Level2(pg, "learned", w)
        for i, g in enumerate(worlds):
            life(ag, body, g, random_tasks(g, 5, rng), ex, a.budget, rng); logs += ag.log
        w, info = fit_rule(logs); fits.append(info)
        print(f"rule round {rnd + 1}: {info}  {dict(zip(NAMES, w.round(2).tolist()))}  {time.time() - t0:.0f}s", flush=True)
    # tasks that the closed cell lengthens
    free = [tuple(c) for c in np.argwhere(~CLOSED)]
    pairs = [(p, q, cell_dist(CLOSED, p)[q] - cell_dist(ORIG, p)[q]) for p in free for q in free]
    pairs = [(np.array(p, float), np.array(q, float)) for p, q, e in pairs if 0 < e < np.inf]
    print(f"{len(pairs)} start/goal cell pairs need a detour when the cell is closed", flush=True)
    res = {}
    E = np.argwhere(np.isfinite(pg.edge_cost())); wall_edge = {}
    for n, g in (("closed", CLOSED), ("original", ORIG)):
        wall_edge[n] = np.zeros((pg.K, pg.K), bool)
        for i, j in E:
            wall_edge[n][i, j] = blocked(ex[i], ex[j], g & ~ORIG)
    print(f"map connections: {len(E)}, blocked by the closed cell: {int(wall_edge['closed'].sum())}", flush=True)
    for world, g in (("closed", CLOSED), ("original", ORIG)):
        for b in ("fixed", "counts", "learned", "told"):
            r = np.random.default_rng(1)                            # same tasks for every agent and world
            L = []
            for _ in range(a.lives):
                T = [pairs[i] for i in r.integers(len(pairs), size=a.tasks)]
                ag = Level2(pg, "learned" if b == "told" else b, w)
                if b == "told":                                     # ceiling: the map without the connections this maze blocks
                    ag.base = np.where(wall_edge[world], np.inf, ag.base)
                L.append(life(ag, body, g, T, ex, a.budget, np.random.default_rng(int(r.integers(1 << 31)))))
            m = lambda k, s: round(float(np.mean([t[k] for l in L for t in l[s]])), 3)
            se = lambda s: round(float(np.std([np.mean([t["ok"] for t in l[s]]) for l in L]) / np.sqrt(len(L))), 3)
            res[f"{world}/{b}"] = {n: dict(success=m("ok", s), success_se=se(s), steps=m("steps", s), fails=m("fails", s), wall_tries=m("wall_tries", s))
                                   for n, s in (("first_task", slice(0, 1)), ("later_tasks", slice(1, None)))}
            res[f"{world}/{b}"]["success_by_task"] = [round(float(np.mean([l[i]["ok"] for l in L])), 2) for i in range(a.tasks)]
            print(f"{world:9s}{b:8s} {res[f'{world}/{b}']}  {time.time() - t0:.0f}s", flush=True)
    out = ROOT / "results" / "pointmaze_ts" / "level2"; out.mkdir(parents=True, exist_ok=True)
    (out / "closed_test_oracle.json").write_text(json.dumps(dict(args=vars(a), rule=dict(zip(NAMES, w.round(3).tolist())), fit=fits, pairs=len(pairs), results=res), indent=1))


if __name__ == "__main__":
    main()
