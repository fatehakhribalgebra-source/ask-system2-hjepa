"""System 2 for the kitchen: a graph of slow states (system2/slow_states.py), built from the training demonstrations (3 Dec 2026).

Node = slow state, edge = a change seen in a demonstration. Route to the goal image's state by Dijkstra, cost
-log P(j | leave i) - log p_works(i, j) + lam * (usual time in i). The target handed to the steering is a REAL remembered
image, `delta` steps after a demonstration made the change i -> j, from the demonstration that looked most like now.
Stuck (much longer in i than usual) = that connection failed once: it becomes dearer for this agent and the route is
planned again. Nothing here uses object labels, rewards or the held-out demonstrations.
"""
from __future__ import annotations

import pickle

import numpy as np
from scipy.sparse.csgraph import dijkstra

from experiments.kitchen.steer import ROOT
from system2.slow_states import SlowStates


def visits(s, r, min_len):
    """runs of the same state in one demonstration: [state, first row, last row]; runs shorter than min_len join the run before"""
    out = []
    for x, i in zip(s, r):
        if out and out[-1][0] == x:
            out[-1][2] = i
        else:
            out.append([int(x), i, i])
    keep = []
    for v in out:
        if keep and (v[2] - v[1] + 1 < min_len or v[0] == keep[-1][0]):
            keep[-1][2] = v[2]
        else:
            keep.append(v)
    return keep


class SlowGraph:
    def __init__(self, Z, M, K=96, lookahead=1, min_len=5, delta=5, lam=0.5, patience=80, tick=5):
        tr = M["split"][M["ep"]] == "train"; rows = np.flatnonzero(tr)
        f = ROOT / "data" / "kitchen" / "dino224" / f"slow_K{K}{'_ho' if (M['split'] == 'held').any() else ''}.pkl"       # never reuse a map that saw the held-out combinations
        if f.exists():
            self.h, lab = pickle.loads(f.read_bytes())
        else:
            self.h = SlowStates(K=K).fit(Z[tr], M["ep"][tr]); lab, _ = self.h.decode(Z[tr], M["ep"][tr]); f.write_bytes(pickle.dumps((self.h, lab)))
        self.K, self.Z, self.lookahead, self.delta, self.lam, self.patience, self.tick = K, Z, lookahead, delta, lam, patience, tick
        N, T, E = np.zeros((K, K)), [[] for _ in range(K)], {}
        for e in np.unique(M["ep"][tr]):
            m = M["ep"][rows] == e; V = visits(lab[m], rows[m], min_len); end = rows[m][-1]
            for v, w in zip(V, V[1:]):
                N[v[0], w[0]] += 1; T[v[0]].append(v[2] - v[1] + 1)
                E.setdefault((v[0], w[0]), []).append((v[1], w[1], min(end, min(w[2], w[1] + delta))))          # entered i, entered j, target image
            T[V[-1][0]].append(V[-1][2] - V[-1][1] + 1)
        self.N, self.E = N, E; self.tau = np.array([np.mean(t) if t else 20.0 for t in T]); self.slow = self.h.slow(Z[rows]); self.pos = np.full(len(Z), -1); self.pos[rows] = np.arange(len(rows))
        with np.errstate(divide="ignore"):
            self.base = -np.log(N / np.maximum(N.sum(1, keepdims=True), 1)) + lam * (self.tau / self.tau.mean())[:, None]
        print(f"slow graph: {K} states, {(N > 0).sum()} connections, usual time in a state {self.tau.mean():.0f} env steps", flush=True)

    def new_agent(self):
        return Agent(self)


class Agent:
    def __init__(self, g):
        self.g, self.p, self.goal, self.cur, self.age, self.img, self.nxt = g, None, None, None, 0, None, None
        self.fail = np.zeros((g.K, g.K)); self.trace = []

    def route(self, s):
        g = self.g; C = g.base + np.log(2 + self.fail) - np.log(1.0)                   # p_works = 1 / (2 + failures), no successes: one life = one task
        D, pre = dijkstra(np.where(np.isfinite(C), C, 0).T, indices=self.goal, return_predecessors=True)
        if not np.isfinite(D[s]):
            return None
        r = [s]
        while r[-1] != self.goal:
            r.append(int(pre[r[-1]]))
        return r

    def target(self, z, zg):
        """-> (row of the remembered image to aim at, or None = the goal image itself), reason"""
        g = self.g; self.p = g.h.belief(z, self.p); s = int(self.p.argmax())
        if self.goal is None:
            self.goal = int(g.h.belief(zg).argmax())
        self.age += g.tick
        if s != self.cur:
            self.cur, self.age, self.img = s, 0, None; self.trace.append(s)
        if s == self.goal:
            return None, "at_goal"
        if self.img is not None and self.age > max(g.patience, 2 * g.tau[s]):
            self.fail[s, self.nxt] += 1; self.age, self.img = 0, None
        if self.img is None:
            r = self.route(s)
            if r is None:
                return None, "no_route"
            k = min(g.lookahead, len(r) - 1); i, j = r[k - 1], r[k]; self.nxt = r[1]
            if k == len(r) - 1 and g.lookahead > 1:
                return None, "goal_next"
            # of the demonstrations that made the change i -> j, the one that looked most like now (slow directions) when it was in i
            c = g.E[(i, j)]; q = g.h.slow(z); d = [((g.slow[g.pos[a:max(a + 1, b)]] - q) ** 2).sum(1).min() for a, b, _ in c]
            self.img = c[int(np.argmin(d))][2]
        return int(self.img), "map"


class MazeMap:
    """The maze's System 2 unchanged (v1 = PaperRGM, pg_* = place graph v2), on every 5th frame of the training demonstrations:
    one tick = 5 env steps, as in the maze."""

    def __init__(self, name, Z, M, lookahead):
        from experiments.pointmaze_ts.eval_s2 import build_s2
        ep = M["ep"]; rows = np.flatnonzero((M["split"][ep] == "train") & (M["t"] % 5 == 0)); E = ep[rows]; eps = np.unique(E)
        dev = np.isin(E, np.random.default_rng(0).choice(eps, len(eps) // 10, replace=False)); self.v1 = name == "v1"
        self.m = build_s2(name, np.asarray(Z[rows], np.float32), None, E, dev, seed=0); self.rows = rows
        if not self.v1:
            self.m.lookahead = lookahead
        print(f"{name}: {getattr(self.m, 'K', '?')} places from {len(eps)} demonstrations", flush=True)

    def new_agent(self):
        import copy
        from types import SimpleNamespace
        a = copy.deepcopy(self.m); a.reset(); rows, v1 = self.rows, self.v1

        def target(z, zg):
            i, info = a.step(z, zg)
            if i is not None:
                i = int(rows[int(a.ex_idx[i]) if v1 else int(i)])
            return i, info.get("reason", "target")
        return SimpleNamespace(target=target, trace=None)           # not on the map itself: PlaceGraph has its own field "target"


def build_map(agent, name, Z, M, lookahead=1):
    if agent != "slow":
        return MazeMap(agent, Z, M, lookahead)
    kw = dict(x.split("=") for x in name.split(",")) if name else {}
    return SlowGraph(Z, M, lookahead=lookahead, **{k: (float(v) if "." in v else int(v)) for k, v in kw.items()})
