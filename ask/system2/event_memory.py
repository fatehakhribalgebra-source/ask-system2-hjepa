# Copied from system2/event_memory.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""System 2 "why": an event list of trials, Beta beliefs read out through kernels, and the choice of where to go.

Protocol section 5.2, run sheet T5.

    mem = EventMemory(kernel_sv=hard_kernel, kernel_sig=hard_kernel)
    trial = TrialBuilder()                       # fed one (where, what) label pair per L1 step
    ...  trial.update(where, what) ...
    mem.add(trial.record(trial_id))              # on trial end
    p_star = mem.choose(cue, candidates, C=1.0, eta=0.0)

A record is (cue, seen wheres, food where or None). It is a LIST entry: two identical trials are two records and
count twice. belief(c, p):  w_r = K_sig(r.cue, c),  m = sum_r w_r max_j K_sv(r.seen_j, p)  (trials that reached p),
n = sum_r w_r K_sv(r.food, p)  (trials that ate at p),  Beta(1 + n, 1 + m - n).
G(p) = -C E[p] - eta Var[p];  p* = argmin_p G(p).

Labels are numpy vectors (where: e.g. a z_sv centroid or a cell centre; what/cue: e.g. a z_sig centroid or a colour).
Hard kernels compare exactly (1 if equal, else 0), which reproduces the counters n[c, k], m[c, k]; Gaussian kernels
exp(-|a - b|^2 / (2 sigma^2)) are the soft version.
"""
from dataclasses import dataclass, field

import numpy as np


def hard_kernel(a, b):
    return float(np.array_equal(np.asarray(a), np.asarray(b)))


def gaussian_kernel(sigma):
    def k(a, b):
        d = np.asarray(a, float) - np.asarray(b, float)
        return float(np.exp(-np.dot(d, d) / (2.0 * sigma ** 2)))
    k.sigma = sigma
    return k


@dataclass
class Record:
    trial: int
    cue: np.ndarray
    seen: list
    food: object = None            # where eating started, or None


@dataclass
class Belief:
    a: float
    b: float

    @property
    def mean(self):
        return self.a / (self.a + self.b)

    @property
    def var(self):
        s = self.a + self.b
        return self.a * self.b / (s * s * (s + 1.0))


class EventMemory:
    def __init__(self, kernel_sv=hard_kernel, kernel_sig=hard_kernel):
        self.records = []           # a list, never a set: identical trials count separately
        self.k_sv, self.k_sig = kernel_sv, kernel_sig

    def add(self, record):
        self.records.append(record)

    def counts(self, cue, p):
        m = n = 0.0
        for r in self.records:
            w = self.k_sig(r.cue, cue)
            if w == 0.0:
                continue
            if r.seen:
                m += w * max(self.k_sv(s, p) for s in r.seen)
            if r.food is not None:
                n += w * self.k_sv(r.food, p)
        return n, m

    def belief(self, cue, p):
        n, m = self.counts(cue, p)
        return Belief(1.0 + n, 1.0 + max(m - n, 0.0))

    def G(self, cue, p, C=1.0, eta=0.0):
        b = self.belief(cue, p)
        return -C * b.mean - eta * b.var

    def choose(self, cue, candidates, C=1.0, eta=0.0, tie_order=None):
        """Index of argmin_p G(p). Exact ties are broken by tie_order (a fixed permutation of the candidates), so
        that re-deciding every step within a trial does not flip between equal candidates."""
        g = np.array([self.G(cue, p, C, eta) for p in candidates])
        best = np.flatnonzero(np.isclose(g, g.min(), rtol=0, atol=1e-12))
        if tie_order is None or len(best) == 1:
            return int(best[0])
        rank = {int(c): k for k, c in enumerate(tie_order)}
        return int(min(best, key=lambda i: rank[int(i)]))


class Debounce:
    """A label counts only after it holds for `hold` consecutive updates. update() returns (label, first_index) once,
    when the label becomes committed (first_index = the update index of the first of the `hold` steps); else None."""

    def __init__(self, hold=2, same=hard_kernel):
        self.hold, self.same = hold, same
        self.cand, self.run, self.start, self.t = None, 0, 0, -1
        self.committed = None

    def update(self, label):
        self.t += 1
        if self.cand is not None and self.same(label, self.cand) == 1.0:
            self.run += 1
        else:
            self.cand, self.run, self.start = label, 1, self.t
        if self.run == self.hold and (self.committed is None or self.same(self.committed, label) != 1.0):
            self.committed = label
            return label, self.start
        return None


@dataclass
class TrialBuilder:
    """Turns one (where, what) label pair per L1 step into a trial record (protocol 5.1-5.2):
    - the cue = the first debounced cue `what`;
    - seen = each debounced where once per trial;
    - food = the where at the first of the two debounced eating steps (at most once: eating ends the trial)."""
    hold: int = 2
    is_cue: object = None          # what -> bool
    is_food: object = None         # what -> bool
    cue: object = None
    seen: list = field(default_factory=list)
    food: object = None
    _wheres: list = field(default_factory=list)

    def __post_init__(self):
        self._db_where = Debounce(self.hold)
        self._db_what = Debounce(self.hold)

    def update(self, where, what):
        self._wheres.append(where)
        w = self._db_where.update(where)
        if w is not None and not any(hard_kernel(w[0], s) == 1.0 for s in self.seen):
            self.seen.append(w[0])
        c = self._db_what.update(what)
        if c is not None:
            label, first = c
            if self.cue is None and self.is_cue(label):
                self.cue = label
            elif self.food is None and self.is_food(label):
                self.food = self._wheres[first]
                if not any(hard_kernel(self.food, s) == 1.0 for s in self.seen):
                    self.seen.append(self.food)      # eating at p means p was reached

    def record(self, trial):
        return Record(trial=trial, cue=self.cue, seen=list(self.seen), food=self.food)
