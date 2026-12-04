"""System 2 that explores a maze it has never seen (4 Dec 2026). Stage 4a: it is told which cell it is in.

Belief: N possible maps (64-bit boards, 1 = free cell). What every map must obey comes from 900 TRAINING mazes: how many walls a maze has, and that the free
cells hang together. Evidence: a move that got through or was blocked (near certain), and at each place reached the JEPA's dreams of its 4 sides
(log odds, calibrated on training mazes). Maps are kept in line with the evidence by Metropolis flips of single cells.

Who chooses the next move (one cell):
  random     any side not known to be a wall
  frontier   the nearest cell not visited, taking every cell not known to be a wall as open               (the rival to beat)
  curious    most information per step: cells not visited, doubtful cells, and the sides that would be dreamt there   (one target at a time)
  routes     dream whole routes: for each first move, walk on through a sample of the possible maps and see how fast new cells come in; take the best
  oracle     frontier on the true map (a ceiling, not a method)
dreams=False leaves the JEPA's dreams out. maps='cells' replaces the joint maps by one independent probability per cell.
"""
from __future__ import annotations

import heapq

import numpy as np

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
U = np.uint64
bit = lambda x, y: 8 * x + y
B = lambda i: U(1) << U(i)
INNER = [bit(x, y) for x in range(1, 7) for y in range(1, 7)]
STEP = [8, -8, 1, -1]
ONE8, ONE1 = U(8), U(1)
grow = lambda f: f | (f << ONE8) | (f >> ONE8) | (f << ONE1) | (f >> ONE1)               # the outer ring is always wall, so nothing wraps round
is_inner = lambda i: 1 <= i // 8 <= 6 and 1 <= i % 8 <= 6


def low(x):
    return x & (~x + ONE1)


def connected(m):
    """(n,) boards -> do the free cells hang together?"""
    f = low(m)
    while True:
        g = grow(f) & m
        if (g == f).all():
            return f == m
        f = g


class Maps:
    def __init__(self, prior, base, rng, n=400, joint=True):
        self.rng, self.n, self.joint = rng, n, joint; w = np.arange(37); lb = np.array([float(np.sum(np.log(np.arange(1, 37)))) - float(np.sum(np.log(np.arange(1, k + 1)))) - float(np.sum(np.log(np.arange(1, 37 - k)))) for k in w])
        self.lw = np.log(prior / prior.sum() + 1e-4) - lb                                # log prior of ONE map with w walls
        self.base = np.log(base / (1 - base)); self.L = np.zeros(64); self.dreamt = {}; self.m = np.zeros(n, U)
        for i in INNER:
            self.m |= np.where(rng.random(n) < base, B(i), U(0))
        if joint:                                                                        # start connected: all open, then mix
            self.m[:] = sum(int(B(i)) for i in INNER); self.walls = np.zeros(n, int); self.mix(40)
        self.p = self.marginal()

    def marginal(self):
        if not self.joint:
            p = np.zeros(64); p[INNER] = 1 / (1 + np.exp(-(self.base + self.L[INNER]))); return p
        return np.array([((self.m >> U(i)) & ONE1).mean() if is_inner(i) else 0.0 for i in range(64)])

    def mix(self, sweeps):
        idx = np.array(INNER)
        for _ in range(int(sweeps * 12)):                                                # 12 single flips per map and sweep
            c = idx[self.rng.integers(0, 36, self.n)]; b = U(1) << c.astype(U); free = (self.m & b) != 0; w2 = self.walls + np.where(free, 1, -1); d = self.lw[w2] - self.lw[self.walls] + np.where(free, -self.L[c], self.L[c])
            go = np.log(self.rng.random(self.n)) < d
            if go.any():
                k = np.flatnonzero(go); new = self.m[k] ^ b[k]; ok = (new != 0) & connected(new); k = k[ok]; self.m[k], self.walls[k] = new[ok], w2[k]

    def tell(self, cells):
        """cells: {cell: log likelihood ratio free : wall to add}"""
        if not cells:
            return
        for c, l in cells.items():
            self.L[c] += l
        if self.joint:
            self.mix(6)
        self.p = self.marginal()

    def sample(self, n):
        if self.joint:
            return self.m[self.rng.integers(0, self.n, n)]
        m = np.zeros(n, U)
        for i in INNER:
            m |= np.where(self.rng.random(n) < self.p[i], B(i), U(0))
        return m


class Explorer:
    def __init__(self, who, start, sides=None, prior=None, base=0.6656, joint=True, seed=0, true=None, R=96, gamma=0.95):
        """sides: log odds [x, y, side] of the JEPA's dreams (None = no dreams), read only at cells that were really reached"""
        self.who, self.s, self.sides, self.base, self.true, self.R, self.gamma, self.rng = who, start, sides, np.log(base / (1 - base)), true, R, gamma, np.random.default_rng(seed)
        self.B = Maps(prior, base, self.rng, joint=joint); self.visited, self.wall, self.dream, self.done, self.route = {start}, set(), {}, False, []; self.arrive(start, first=True)

    # ------------------------------------------------------------------------------------------------ evidence
    def arrive(self, c, first=False):
        new = first or c not in self.visited; self.s = c; self.visited.add(c); E = {}
        if new:
            E[c] = 8.0 - self.B.L[c]
            if self.sides is not None:
                for j, d in enumerate(STEP):
                    n, l = c + d, self.sides[c // 8, c % 8, j]
                    if np.isfinite(l) and n not in self.visited and n not in self.wall:
                        o = self.dream.setdefault(n, []); old = np.mean(o) if o else 0.0; o.append(float(l) - self.base); E[n] = float(np.mean(o)) - old      # several dreams of one cell are not independent: use their mean
        self.B.tell(E)

    def blocked(self, c):
        self.wall.add(c); self.B.tell({c: -8.0 - self.B.L[c]})

    # ------------------------------------------------------------------------------------------------ choice
    def sides_open(self):
        return [self.s + d for d in STEP if is_inner(self.s + d) and self.s + d not in self.wall]

    def walk(self, free, goal):
        """first move of a shortest way over cells in `free` to the nearest cell in `goal`"""
        q, came = [self.s], {self.s: None}
        while q:
            nq = []
            for c in q:
                if c in goal:
                    while came[c] != self.s:
                        c = came[c]
                    return c
                o = self.rng.permutation(4)
                nq += [n for n in (c + STEP[j] for j in o) if n in free and n not in came and not came.update({n: c})]
            q = nq
        return None

    def act(self):
        """next cell to move to, or None: nothing left to learn"""
        if self.who == "random":
            return int(self.rng.choice(self.sides_open()))
        if self.who == "oracle":
            f = {i for i in INNER if not self.true[i // 8, i % 8]}; return self.walk(f, f - self.visited)
        if self.who == "frontier":
            sure = self.wall if self.sides is None else self.wall | {i for i in INNER if self.B.p[i] < 0.5 and i not in self.visited}
            f = set(INNER) - sure; a = self.walk(f, f - self.visited)
            return a if a is not None or self.sides is None else self.walk(set(INNER) - self.wall, set(INNER) - self.wall - self.visited)      # then the cells it doubts
        return self.routes() if self.who == "routes" else self.curious()

    def left(self):
        """information still to be had, in bits: doubtful cells"""
        p = self.B.p[INNER].clip(1e-4, 1 - 1e-4); return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)).sum())

    def curious(self, place=1.0, dream=0.6):
        p = self.B.p.clip(1e-4, 1 - 1e-4); H = -(p * np.log2(p) + (1 - p) * np.log2(1 - p)); best, came, D = (0.0, None), {}, {self.s: (0.0, 1.0)}; q = [(0.0, self.s)]
        while q:                                                                         # cheapest way in expected steps: a doubtful cell costs extra
            c0, c = heapq.heappop(q)
            if c0 > D[c][0]:
                continue
            if c != self.s and c not in self.visited:
                i = p[c] * place + H[c] + (dream * p[c] * sum(H[c + d] for d in STEP if is_inner(c + d) and c + d not in self.visited) if self.sides is not None else 0.0); v = D[c][1] * i / c0
                if v > best[0]:
                    best = (v, c)
            for n in (c + d for d in STEP):
                if is_inner(n) and n not in self.wall:
                    k = c0 + 1 + 4 * (1 - p[n]) * (n not in self.visited)
                    if n not in D or k < D[n][0]:
                        D[n] = (k, D[c][1] * (1.0 if n in self.visited else p[n])); came[n] = c; heapq.heappush(q, (k, n))
        c = best[1]
        if c is None or best[0] < 0.004:
            return None
        while came[c] != self.s:
            c = came[c]
        return c

    def routes(self, horizon=45):
        """dream whole routes through a sample of possible maps"""
        o = self.sides_open(); m0 = self.B.sample(self.R); vis = U(0)
        for c in self.visited:
            vis |= B(c)
        if not ((m0 & ~vis) != 0).any() or self.left() < 0.15:
            return self.curious()
        n = len(o); m = np.tile(m0, n); here = B(self.s); pos = np.repeat(np.array([B(c) for c in o], U), self.R); free = (m & pos) != 0; t = np.where(free, 1.0, 1.2); pos = np.where(free, pos, here); seen = np.full(len(m), vis, U)
        g = np.where((seen & pos) == 0, self.gamma ** t, 0.0); seen = seen | pos
        while True:                                                                      # nearest cell not visited, again and again
            todo = m & ~seen; f = pos.copy(); d = np.zeros(len(m)); live = (todo != 0) & (t < horizon)
            if not live.any():
                break
            for _ in range(36):
                w = live & ((f & todo) == 0)
                if not w.any():
                    break
                f = np.where(w, grow(f) & m, f); d += w
            hit = live & ((f & todo) != 0); h = f & todo
            h = np.where(self.rng.random(len(m)) < 0.5, low(h), high(h)); pos = np.where(hit, h, pos); t = np.where(hit, t + d, horizon); g += np.where(hit, self.gamma ** t, 0.0); seen = np.where(hit, seen | pos, seen)
        v = g.reshape(n, self.R).mean(1); return int(o[int(v.argmax())])


def high(x):
    for s in (1, 2, 4, 8, 16, 32):
        x = x | (x >> U(s))
    return x & ~(x >> ONE1)
