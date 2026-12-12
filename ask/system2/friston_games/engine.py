# Copied from system2/friston_games/engine.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Exact discrete active inference over a small joint state space (numpy only).

Shared by the two Friston games played by the ant (docs/design: "Ant T-maze games", 8 Dec 2026):
  game 1 = T-maze (cue -> arm), game 2 = three balls with a hidden rule (Friston et al. 2025, arXiv:2512.21129).

Design choices (stated, so they can be checked against the papers):
- Factors are enumerated into one joint state space (game 1: 8 states, game 2: 432). Beliefs are exact Bayes filters
  (the paper, footnote 2: exact marginals are allowed; static factors make the filter equal the smoother).
- Expected free energy for one move, under the predictive belief qs1 = B[u] qs and joint outcome likelihood L(o|s):
      G = -IG_states - E[ln P(o|c)] - IG_parameters - IG_models
  with IG_states = H[p(o)] - E_qs1 H[L(.|s)]  (equal to risk + ambiguity minus utility, eq. 2),
  IG_parameters = qs1 . sum_o A W  with W = 1/2 (1/a - 1/a0)  (novelty, eq. 5),
  IG_models by Bayesian model reduction, first move only (eq. 10-11, "restrict ... to the next action").
- Planning is sophisticated (belief-updating) to a fixed depth: G(qs) = G1(qs,u) + E_o[ softmax-weighted G of the
  next move under the updated belief ]. Each term can be switched off for the ablations.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

try:
    from scipy.special import gammaln
except ImportError:  # pragma: no cover
    gammaln = np.vectorize(math.lgamma, otypes=[float])

EPS = 1e-16


def log_softmax(x):
    x = np.asarray(x, float)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def softmax(x, axis=-1):
    x = np.asarray(x, float)
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def entropy_cols(A):
    """Entropy of each column of a (O, S) likelihood."""
    return -(A * np.log(A + EPS)).sum(0)


def ln_beta_cols(a):
    """ln B(a) for each column of Dirichlet counts a (O, ...)."""
    return gammaln(a).sum(0) - gammaln(a.sum(0))


class JointSpace:
    """Enumerates factor combinations: index <-> tuple of factor levels."""

    def __init__(self, sizes):
        self.sizes = tuple(sizes)
        self.S = int(np.prod(sizes))
        self.levels = np.array(list(itertools.product(*[range(n) for n in sizes])), dtype=int)  # (S, F)

    def index(self, levels):
        return int(np.ravel_multi_index(tuple(levels), self.sizes))

    def mask(self, factor, value):
        return (self.levels[:, factor] == value).astype(float)


class Modality:
    """One outcome modality. Fixed likelihood A (O, S), or learnable with Dirichlet counts a (O, S)."""

    def __init__(self, name, A=None, a=None, lnC=None):
        self.name = name
        self.a0 = None if a is None else np.array(a, float)          # prior counts (for novelty and BMR)
        self.a = None if a is None else np.array(a, float)           # posterior counts
        self._A = None if A is None else np.array(A, float)
        O = (self._A if self._A is not None else self.a).shape[0]
        self.lnC = np.zeros(O) if lnC is None else np.asarray(lnC, float)

    @property
    def learnable(self):
        return self.a is not None

    @property
    def A(self):
        if self._A is not None:
            return self._A
        return self.a / self.a.sum(0, keepdims=True)

    @property
    def O(self):
        return self.A.shape[0]

    def W(self):
        """Novelty weights 1/2 (1/a - 1/sum a) (Friston et al. 2016/2025, eq. 5)."""
        if not self.learnable:
            return None
        return 0.5 * (1.0 / self.a - 1.0 / self.a.sum(0, keepdims=True))


class ModelSpace:
    """Reduced models of one learnable modality (eq. 7-9, 12-13): a list of prior count tensors a_m (O, S)."""

    def __init__(self, a_models, modality: Modality):
        self.am = np.asarray(a_models, float)                        # (M, O, S)
        self.mod = modality
        self.lnB_am = ln_beta_cols(np.moveaxis(self.am, 1, 0)).sum(-1)   # (M,)  sum over columns of ln B(a_m)

    def log_post(self, a_post=None):
        """ln P(m | o) up to a constant, from BMR of the accumulated counts (eq. 9, uniform prior over m)."""
        a_post = self.mod.a if a_post is None else a_post
        a_pm = a_post[None] - self.mod.a0[None] + self.am             # (M, O, S)
        lp = ln_beta_cols(np.moveaxis(a_pm, 1, 0)).sum(-1) - self.lnB_am   # ln P(o|m) = ln B(a_pm) - ln B(a_m)
        return lp - np.logaddexp.reduce(lp)

    def log_post_cols(self, a_post_cols, cols):
        """Same, but only the columns `cols` differ from the current posterior (fast for imagined updates).
        a_post_cols: (..., O, len(cols)). Returns (..., M) log posteriors (normalised)."""
        base = self._base if self._base is not None else self._base_terms()   # (M, S) per-column lnB(a_pm)
        keep = base.sum(-1) - base[:, cols].sum(-1)                   # (M,)
        a_pm = a_post_cols[..., None, :, :] - self.mod.a0[None, :, cols] + self.am[:, :, cols]   # (..., M, O, C)
        new = (gammaln(a_pm).sum(-2) - gammaln(a_pm.sum(-2))).sum(-1)                           # (..., M)
        lp = keep + new - self.lnB_am
        return lp - np.logaddexp.reduce(lp, axis=-1, keepdims=True)

    _base = None

    def cache_base(self):
        """Cache the per-column terms of the current posterior (call after every learning step; cheap to redo)."""
        self._base = self._base_terms()

    def invalidate(self):
        self._base = None

    def _base_terms(self):
        a_pm = self.mod.a[None] - self.mod.a0[None] + self.am
        return gammaln(a_pm).sum(1) - gammaln(a_pm.sum(1))            # (M, S)

    def occam(self):
        """Log odds that the best model beats all others (eq. 12). Returns (m*, log odds)."""
        lp = self.log_post()
        m = int(np.argmax(lp))
        rest = np.logaddexp.reduce(np.delete(lp, m)) if len(lp) > 1 else -np.inf
        return m, float(lp[m] - rest)


class Agent:
    """Exact active-inference agent over a joint space with deterministic or stochastic transitions per action."""

    def __init__(self, space: JointSpace, modalities, B, D, gamma=16.0, depth=2,
                 use_states=True, use_params=True, use_models=True, use_utility=True,
                 model_space: ModelSpace | None = None, model_modality: int | None = None, rng=None, branch=True):
        self.branch = branch                                          # False: no belief updating inside a plan
        self.space, self.mods = space, list(modalities)
        self.B = np.asarray(B, float)                                 # (U, S, S): B[u][s', s]
        self.D = np.asarray(D, float)
        self.gamma, self.depth = gamma, depth
        self.use_states, self.use_params, self.use_models, self.use_utility = use_states, use_params, use_models, use_utility
        self.ms, self.mm = model_space, model_modality
        self.rng = rng or np.random.default_rng(0)
        self.qs = self.D / self.D.sum()
        self.refresh()

    # ------------------------------------------------------------------ generative-model caches
    def refresh(self):
        """Recompute the joint outcome likelihood L (Ojoint, S), preferences and novelty after learning."""
        As = [m.A for m in self.mods]
        self.shape_o = tuple(m.O for m in self.mods)
        L = np.ones((1, self.space.S))
        lnC = np.zeros(1)
        for m, A in zip(self.mods, As):
            L = (L[:, None, :] * A[None, :, :]).reshape(-1, self.space.S)
            lnC = (lnC[:, None] + m.lnC[None, :]).reshape(-1)
        self.L, self.lnC = L, lnC
        self.HL = entropy_cols(L)                                     # (S,) ambiguity per state
        nov = np.zeros(self.space.S)
        for m in self.mods:
            if m.learnable:
                nov += (m.A * m.W()).sum(0)
        self.nov_s = nov

    # ------------------------------------------------------------------ inference
    def predict(self, u, qs=None):
        return self.B[u] @ (self.qs if qs is None else qs)

    def observe(self, o, qs_pred, known=None):
        """o: tuple of outcome indices per modality. known: {factor: level} facts reported by the world."""
        q = qs_pred.reshape(self.space.sizes)
        for f, v in (known or {}).items():                            # a reported fact REPLACES the prediction for
            m = q.sum(axis=f, keepdims=True)                          # that factor (e.g. a failed walk: the ant is at
            q = np.zeros_like(q)                                      # H, not at the B it was sent to); beliefs about
            idx = [slice(None)] * q.ndim; idx[f] = slice(v, v + 1)    # the other factors are kept
            q[tuple(idx)] = m
        prior = q.reshape(-1)
        lik = np.ones(self.space.S)
        for mod, k in zip(self.mods, o):
            lik = lik * mod.A[k]
        q = prior * lik
        if q.sum() <= 0:                                              # outcome impossible under the model: keep facts only
            q = prior.copy()
        self.qs = q / q.sum()
        return self.qs

    # ------------------------------------------------------------------ expected free energy
    def _g1(self, QS1):
        """One-move G for a batch of predictive beliefs QS1 (N, S). Returns G (N,), p(o) (N, Oj)."""
        po = QS1 @ self.L.T                                           # (N, Oj)
        G = np.zeros(len(QS1))
        if self.use_states:
            H = -(po * np.log(po + EPS)).sum(-1)
            G -= H - QS1 @ self.HL
        if self.use_utility:
            G -= po @ self.lnC
        if self.use_params:
            G -= QS1 @ self.nov_s
        return G, po

    def _posteriors(self, QS1):
        """Beliefs after each joint outcome: (N, Oj, S) (unnormalised rows with zero mass are left as zeros)."""
        P = QS1[:, None, :] * self.L[None, :, :]
        Z = P.sum(-1, keepdims=True)
        return np.where(Z > 0, P / np.maximum(Z, EPS), 0.0)

    def _model_ig(self, QS1):
        """Expected information gain over models for each predictive belief (first move only), via BMR."""
        mod = self.mods[self.mm]
        cols = np.nonzero(QS1.max(0) > 1e-12)[0]
        self.ms.cache_base()
        lp0 = self.ms.log_post()                                      # (M,)
        p0 = np.exp(lp0)
        A = mod.A                                                     # (Og, S)
        out = np.zeros(len(QS1))
        for n, q in enumerate(QS1):
            c = cols[q[cols] > 1e-12]
            pog = A[:, c] @ q[c]                                      # (Og,)
            ig = 0.0
            for k in np.nonzero(pog > 1e-12)[0]:
                a_cols = mod.a[:, c].copy()
                a_cols[k] += q[c]
                lp1 = self.ms.log_post_cols(a_cols, c)
                ig += pog[k] * float((np.exp(lp1) * (lp1 - lp0)).sum())
            out[n] = ig
        return out

    def _G_batch(self, Q, depth, first):
        """G (N, U) for a batch of current beliefs Q (N, S), planning `depth` moves (sophisticated, batched)."""
        N, S = Q.shape
        U = self.B.shape[0]
        QS1 = np.einsum('uts,ns->nut', self.B, Q).reshape(N * U, S)   # predictive beliefs
        G, po = self._g1(QS1)
        if first and self.use_models and self.ms is not None:
            G = G - np.concatenate([self._model_ig(QS1[i * U:(i + 1) * U]) for i in range(N)])
        if depth > 1 and not self.branch:                             # classic: plan on expected beliefs, no updating
            Gn = self._G_batch(QS1, depth - 1, first=False)           # (N*U, U)
            w = softmax(-self.gamma * Gn, axis=-1)
            G = G + (w * Gn).sum(-1)
        elif depth > 1:
            live = np.nonzero(po.reshape(-1) > 1e-12)[0]              # (N*U*Oj) branches with mass
            Oj = po.shape[1]
            Gnext = np.zeros(N * U * Oj)
            if len(live):
                b = live // Oj
                P = QS1[b] * self.L[live % Oj]
                P = P / P.sum(-1, keepdims=True)
                Gn = self._G_batch(P, depth - 1, first=False)         # (Nl, U)
                w = softmax(-self.gamma * Gn, axis=-1)
                Gnext[live] = (w * Gn).sum(-1)
            G = G + (po * Gnext.reshape(N * U, Oj)).sum(-1)
        return G.reshape(N, U)

    def G_actions(self, qs=None, depth=None):
        """G for every action from belief qs (default: current belief)."""
        qs = self.qs if qs is None else qs
        return self._G_batch(qs[None], self.depth if depth is None else depth, first=True)[0]

    def act(self, allowed=None):
        G = self.G_actions()
        if allowed is not None:
            G = np.where(allowed, G, np.inf)
        p = softmax(-self.gamma * G)
        u = int(self.rng.choice(len(p), p=p))
        return u, G, p
