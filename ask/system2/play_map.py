# Copied from system2/play_map.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""System 2 with a map made only from its own play: places from the picture, no cells, no positions, no walls (4 Dec 2026).

A place is a remembered picture (its latent). Every place has 4 sides (push directions). For each side the map keeps
  guess   before trying: level 2's P(it goes somewhere) and the latent it expects to see there (ask/system2/hop_level.py)
  lived   how often a try went somewhere / did not, and where it led
Belief that side j of place i is open: (w * guess + through) / (w + through + stuck): the guess is worth w tries, then reality takes over.
Where the agent is: the nearest remembered picture, if closer than `same` x the usual length of a hop in the latent; otherwise a place it does not know.

Next experiment (a side of some place), by who:
  random    any side of the present place
  nearest   the nearest side never tried, all sides alike (no guesses)
  guess     the nearest side never tried that level 2 thinks is open and leads to a place not known yet; then the others
  curious   most information per hop of travel: new places expected there + doubt about the side (a rule of thumb, 4 Dec afternoon)
  efe       least expected free energy G, in nats. An experiment u = travel to place i, try side j. Its outcome o is one of: stuck | a place I know | a new place
              G(u) =  - what is there        H[ Q(o | u) ]: the hidden fact 'what is behind this side' is settled by the outcome (outcome taken as unambiguous)
                      - how reliable is it   information about the side's success rate, Beta(a, b), from one more try
                      - new questions        Q(new) x what a new place would let it ask: 4 sides x the average 'what is there' so far, worth `later`
                      (level 2's guesses are kept between 5 % and 95 %: it is wrong in about 4 % of the cases where it is sure, and an agent that believes it locks itself in)
              + time                 `hop` nats for every hop, travel included: the only preference in here, there is no goal
            Q(u) ~ exp(-G); the least G is taken. Doing nothing has G = 0: when every experiment costs more than it teaches, it stops.
On the way it aims up to `ahead` places ahead along sides it has lived through.
"""
from __future__ import annotations

import heapq

import numpy as np

OPP = [1, 0, 3, 2]
from scipy.special import digamma

Hn = lambda q: float(-(q[q > 0] * np.log(q[q > 0])).sum())


def rate_info(a, b):
    """information (nats) about a success rate ~ Beta(a, b) from one more try"""
    m = a / (a + b); return Hn(np.array([m, 1 - m])) + m * (digamma(a + 1) - digamma(a + b + 1)) + (1 - m) * (digamma(b + 1) - digamma(a + b + 1))


H2 = lambda p: 0.0 if p <= 0 or p >= 1 else float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


class PlayMap:
    def __init__(self, hop, who="curious", same=0.45, w=1.0, ahead=3, patience=5, back=0.8, hop_cost=0.1, later=1.0, seed=0):
        self.hop, self.tau, self.who, self.w, self.ahead, self.patience, self.back, self.rng = hop, same * hop, who, w, ahead, patience, back, np.random.default_rng(seed)
        self.hop_cost, self.later, self.record, self.looks = hop_cost, later, [], 0
        self.Z = np.zeros((0, 384), np.float32); self.thru, self.stuck, self.to, self.p0, self.land = [], [], [], [], []      # per place: 4 counts, 4 counts, 4 places (-1), 4 guesses, 4 latents
        self.cur, self.plan, self.task, self.age, self.done, self.log = None, [], None, 0, False, []

    # ------------------------------------------------------------------------------------------------ places
    def where(self, z):
        if not len(self.Z):
            return None, np.inf
        d = np.linalg.norm(self.Z - z, axis=1); k = int(d.argmin()); return (k if d[k] < self.tau else None), float(d[k])

    def add(self, z, guess):
        """guess(z) -> P(open) (4,), landing latents (4, 384)"""
        p, l = guess; p = np.clip(p, 0.05, 0.95) if self.who == "efe" else p; self.Z = np.concatenate([self.Z, z[None]]); self.thru.append(np.zeros(4)); self.stuck.append(np.zeros(4)); self.to.append(np.full(4, -1)); self.p0.append(np.asarray(p, float)); self.land.append(np.asarray(l)); return len(self.Z) - 1

    def p(self, i, j):
        k = self.who in ("curious", "guess", "efe"); w = self.w if k else 0.5; g = self.p0[i][j] if k else 0.5; return (w * g + self.thru[i][j]) / (w + self.thru[i][j] + self.stuck[i][j])

    def lived(self, i, j, k):
        """tried side j of place i and ended in place k"""
        if k == i:
            self.stuck[i][j] += 1
        else:
            self.thru[i][j] += 1; self.to[i][j] = k
            if self.to[k][OPP[j]] < 0 and self.stuck[k][OPP[j]] == 0:                     # the way back: believed, not lived
                self.to[k][OPP[j]] = i

    # ------------------------------------------------------------------------------------------------ routes
    def ways(self, s):
        """cheapest way from s to every place over sides that led somewhere: cost = 1 / belief"""
        D, came, q = {s: 0.0}, {}, [(0.0, s)]
        while q:
            c, i = heapq.heappop(q)
            if c > D[i]:
                continue
            for j in range(4):
                k = int(self.to[i][j])
                if k >= 0:
                    b = (self.back + self.thru[i][j]) / (1 + self.thru[i][j] + self.stuck[i][j]); n = c + 1 / max(b, 0.05)
                    if n < D.get(k, np.inf):
                        D[k] = n; came[k] = (i, j); heapq.heappush(q, (n, k))
        return D, came

    def route(self, came, s, g):
        r = []
        while g != s:
            i, j = came[g]; r.append((i, j, g)); g = i
        return r[::-1]

    def new_there(self, i, j):
        """belief that side j of i leads to a place not known yet: far from every known picture"""
        if self.who not in ("curious", "guess", "efe"):
            return 1.0
        d = np.linalg.norm(self.Z - self.land[i][j], axis=1); d[i] = np.inf; m = d.min() if len(d) > 1 else np.inf; return float(1 / (1 + np.exp(-(min(m, 3 * self.hop) / self.hop - 0.5) * 12)))

    def choose(self):
        """-> (route to a place, side to try there) or None"""
        s = self.cur; D, came = self.ways(s)
        if self.who == "random":
            return [], int(self.rng.integers(4))
        if self.who == "efe":
            return self.choose_efe(s, D, came)
        best = (1e-3, None)
        for i, c in D.items():
            for j in range(4):
                if self.to[i][j] >= 0:
                    continue
                p, n = self.p(i, j), self.stuck[i][j]
                if self.who == "nearest":
                    v = 1 / (1 + c) if n == 0 else 0.0
                elif self.who == "guess":
                    v = (1 if n == 0 and self.p0[i][j] > 0.5 and self.new_there(i, j) > 0.5 else 0.01 if n == 0 else 0.0) / (1 + c)
                else:
                    v = (p * self.new_there(i, j) + 0.5 * H2(p)) / (1 + c)
                    if n and p < 0.35:
                        v *= 0.1
                v *= 1 + 1e-3 * self.rng.random()
                if v > best[0]:
                    best = (v, (i, j))
        if best[1] is None:
            return None
        return self.route(came, s, best[1][0]), best[1][1]

    def choose_efe(self, s, D, came):
        C = []
        for i, c in D.items():
            for j in range(4):
                if self.to[i][j] < 0:
                    p, n = self.p(i, j), self.new_there(i, j); q = np.array([1 - p, p * (1 - n), p * n]); C.append([i, j, c, p, n, Hn(q), rate_info(self.w * self.p0[i][j] + 0.5 + self.thru[i][j], self.w * (1 - self.p0[i][j]) + 0.5 + self.stuck[i][j])])
        if not C:
            return None
        ask = 4 * float(np.mean([x[5] for x in C])); E = []                               # what a new place would let it ask
        for i, j, c, p, n, what, rate in C:
            new, time = p * n * ask * self.later, self.hop_cost * (c + 1); E.append((time - what - rate - new, i, j, c, p, n, what, rate, new, time))
        E.sort(key=lambda x: x[0]); g = np.array([x[0] for x in E]); q = np.exp(-(np.r_[g, 0.0] - min(g.min(), 0.0))); q /= q.sum()
        self.record.append(dict(look=self.looks, at=s, places=len(self.Z), stop=round(float(q[-1]), 3), options=[dict(i=int(x[1]), j=int(x[2]), G=round(x[0], 3), hops=round(x[3] + 1, 2), open=round(x[4], 3), new=round(x[5], 3), what=round(x[6], 3), rate=round(x[7], 3), ask=round(x[8], 3), time=round(x[9], 3), Q=round(float(v), 3)) for x, v in zip(E[:8], q)]))
        if E[0][0] >= 0:
            return None
        return self.route(came, s, E[0][1]), E[0][2]

    # ------------------------------------------------------------------------------------------------ one look (5 env steps)
    def look(self, z, guess):
        """z: latent now; guess: function z -> (P(open), landings). -> target latent, or None when there is nothing left to learn"""
        k, _ = self.where(z); self.looks += 1
        if self.cur is None:
            self.cur = k if k is not None else self.add(z, guess(z)); self.last = z
        self.age += 1; still = np.linalg.norm(z - self.last) < 0.25 * self.hop; self.last = z
        if self.task is not None:
            kind, i, j, g = self.task
            if kind == "go":                                                              # on the way along known places
                if k is not None and k in self.on and k != self.cur:
                    for a, b, c in self.on_route[: self.on[k] + 1]:
                        if self.to[a][b] == c:
                            self.thru[a][b] += 1
                    self.cur = k; self.plan = self.on_route[self.on[k] + 1:]; self.task = None
                elif self.age >= self.patience + 2 * (len(self.on) - 1):
                    a, b, _c = self.on_route[0]; self.stuck[a][b] += 1
                    if self.stuck[a][b] > self.thru[a][b] + 1:                            # it does not lead there after all
                        self.to[a][b] = -1
                    self.cur = k if k is not None else self.add(z, guess(z)); self.plan, self.task, self.next = [], None, None
            elif k is not None and k != i:                                               # a try reached a place it knows
                self.lived(i, j, k); self.cur, self.task, self.next = k, None, None
            elif (k is None and (far := np.linalg.norm(z - self.Z[i])) >= 0.65 * self.hop and (still or np.linalg.norm(z - self.land[i][j]) < 0.5 * self.hop or far >= 0.95 * self.hop)) or (k == i and still and self.age >= 2) or self.age >= self.patience:
                # a new place: far enough from the last one, and it looks as expected, or it stands still, or it is a whole hop away; stuck: it stands where it was
                n = k if k is not None else self.add(z, guess(z)); self.lived(i, j, n); self.log.append((i, j, n)); self.cur, self.task, self.next = n, None, None
        if self.task is None:
            if not self.plan and getattr(self, "next", None) is None:
                c = self.choose()
                if c is None:
                    self.done = True; return None
                self.plan, self.next = c
            self.age = 0
            if self.plan:
                r = self.plan[: self.ahead]; self.on_route = self.plan; self.on = {c: n for n, (_a, _b, c) in enumerate(r)}; g = r[-1][2]; self.task = ("go", *r[0]); self.target = self.Z[g]
            else:
                i, j = self.cur, self.next; self.task = ("try", i, j, -1); self.target = self.land[i][j]
        return self.target
