"""Level 2: is a connection of my old map still open here? (3 Dec 2026)

Level 1 (PlaceGraph) is a map of one maze and may be memorised. Level 2 keeps, for the world the agent is in NOW, the
successes and failures of its own moves, and turns them into a belief p_ij that the move i -> j works. A route costs
base_ij / p_ij: the expected price when a move has to be retried until it works.

  belief 'fixed'    p = 1: the old map, whatever happens
  belief 'counts'   p = (1 + succ) / (2 + succ + fail) of that one connection, no prior knowledge
  belief 'learned'  logistic rule on this connection's record, the record of connections beside it (one wall blocks
                    several), and the share of all moves that failed (how much this world differs from the map). Its few
                    weights are fitted on the agent's own outcomes in OTHER mazes, so it is a rule, not a map.

One outcome per attempt: success = the next place is closer to the goal on the plan that was followed; failure = it is
not, or the agent is still in the same place after tau + 2 sigma + 1 steps. No positions, walls or rewards are used.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import dijkstra

NAMES = ("bias", "own_fail", "own_succ", "near_fail", "near_succ", "world_fail_rate")


class Level2:
    def __init__(self, pg, belief="counts", w=None, p_min=0.01):
        self.K, self.belief, self.w, self.p_min = pg.K, belief, w, p_min
        self.base = pg.edge_cost()                                  # -log P(j|i) + lam * dwell; inf = never seen
        self.patience = pg.tau_d + 2 * pg.sig_d + 1
        n = pg.n0 + pg.n0.T
        A = n > np.maximum(n.max(1, keepdims=True), 1) / 16        # places next to each other (v1's cut), or the same
        self.A = (A | A.T | np.eye(self.K, dtype=bool)).astype(float)
        self.new_world()

    def new_world(self):
        self.F, self.S = np.zeros((self.K, self.K)), np.zeros((self.K, self.K))
        self.log = []                                               # (features before the attempt, outcome, i, j)
        self.new_task(None)

    def new_task(self, goals):
        self.goals = goals
        self.cur, self.src, self.tgt, self.age = None, None, None, 0

    def features(self):
        nf, ns = self.A @ self.F @ self.A.T - self.F, self.A @ self.S @ self.A.T - self.S
        rate = (self.F.sum() + 1) / (self.F.sum() + self.S.sum() + 4)
        return np.stack([np.ones_like(nf), np.log1p(self.F), np.log1p(self.S), np.log1p(nf), np.log1p(ns), np.full_like(nf, np.log(rate / (1 - rate)))], -1)

    def p_open(self, X=None):
        if self.belief == "fixed":
            return np.ones((self.K, self.K))
        if self.belief == "counts":
            return (1 + self.S) / (2 + self.S + self.F)
        X = self.features() if X is None else X
        return np.clip(1 / (1 + np.exp(-(X @ self.w))), self.p_min, 1)

    def _record(self, ok):
        i, j = self.src, self.tgt
        self.log.append((self.X[i, j].copy(), bool(ok), i, j))      # a view would keep the whole table alive
        (self.S if ok else self.F)[i, j] += 1
        self.src = None

    def step(self, s):
        """s: the place the agent is in. -> the place to move to, or None (head for the goal itself)."""
        if self.src is not None:
            self.age += 1
            if s != self.src:
                self._record(self.D[s] < self.D[self.src])
            elif self.age > self.patience[s]:
                self._record(False)
        if s in self.goals:
            self.src = None
            return None
        if self.src is None:                                        # (re)plan with what is believed now
            self.X = self.features()
            C = self.base / self.p_open(self.X)
            self.D, pre, _ = dijkstra(np.where(np.isfinite(C), C, 0).T, indices=sorted(self.goals), min_only=True, return_predecessors=True)
            if not np.isfinite(self.D[s]):
                return None
            self.src, self.tgt, self.age = s, int(pre[s]), 0
        return self.tgt


def fit_rule(logs, l2=1.0, iters=50):
    """Logistic regression (Newton) of the outcome on the features. The evidence weights must point the right way."""
    X, y = np.array([l[0] for l in logs]), np.array([l[1] for l in logs], float)
    w = np.zeros(X.shape[1]); R = np.diag([0] + [l2] * (X.shape[1] - 1))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        w = w - np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + R + 1e-6 * np.eye(len(w)), X.T @ (p - y) + R @ w)
    p = np.clip(1 / (1 + np.exp(-X @ w)), 1e-6, 1 - 1e-6)
    ll = float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))); b = y.mean()
    return w, dict(n=len(y), success_rate=round(float(b), 3), loglik=round(ll, 4), loglik_constant=round(float(b * np.log(b) + (1 - b) * np.log(1 - b)), 4))
