"""Slow level: the latent's slow directions, and a small set of slow STATES that change rarely (3 Dec 2026).

1. Slow directions (slow feature analysis, closed form): the directions of the latent that change least from one moment to
   the next, relative to their overall spread. No labels.
2. Slow states: a hidden Markov model on these directions. Every frame belongs to one of K states; a state lasts; the shared
   covariance absorbs what moves inside a state (the arm passing in front of the objects). Fitted by EM on whole episodes.
   Frames are far from independent, so the evidence of one frame counts `temper` (< 1).
3. Online: the same model as a filter, so one blurred frame does not change the state.
"""
from __future__ import annotations

import numpy as np
import torch


class SlowStates:
    def __init__(self, K=96, d_pca=256, d_slow=16, lag=5, temper=0.1, stay=0.98, alpha=0.02, seed=0):
        self.K, self.d_pca, self.d_slow, self.lag, self.temper, self.stay, self.alpha, self.seed = K, d_pca, d_slow, lag, temper, stay, alpha, seed

    # ---------------------------------------------------------------- slow directions
    def fit_slow(self, Z, EP):
        Z = np.asarray(Z, np.float32)[:, :self.d_pca]; self.mu, self.sd = Z.mean(0), Z.std(0)
        W = (Z - self.mu) / self.sd; ok = EP[self.lag:] == EP[:-self.lag]
        D = (W[self.lag:] - W[:-self.lag])[ok]; ev, V = np.linalg.eigh(D.T @ D / len(D))
        self.V = V[:, :self.d_slow].astype(np.float32); self.slowness = ev[:self.d_slow]
        self.ss = (W @ self.V).std(0)
        return self

    def slow(self, Z):
        return ((np.asarray(Z, np.float32)[..., :self.d_pca] - self.mu) / self.sd @ self.V) / self.ss

    # ---------------------------------------------------------------- states
    def _pad(self, S, EP, dv):
        eps = np.unique(EP); idx = [np.flatnonzero(EP == e) for e in eps]; T = max(map(len, idx))
        X = torch.zeros(len(eps), T, S.shape[1], device=dv, dtype=torch.float64); m = torch.zeros(len(eps), T, dtype=torch.bool, device=dv)
        for i, r in enumerate(idx):
            X[i, :len(r)] = torch.as_tensor(S[r], device=dv).double(); m[i, :len(r)] = True
        return X, m, idx

    def _emit(self, X):
        """log p(x | state), tempered, (..., K)"""
        Y, C = X @ self.Lw, self.C @ self.Lw
        return -0.5 * self.temper * ((Y ** 2).sum(-1, keepdim=True) - 2 * Y @ C.T + (C ** 2).sum(-1))

    def _fb(self, X, m):
        """forward-backward over padded episodes -> gamma (E, T, K), xi (K, K), log-likelihood per frame"""
        E, T, _ = X.shape; b = self._emit(X); bm = b.max(-1, keepdim=True).values; B = torch.exp(b - bm) * m[..., None] + (~m[..., None]).double()
        A = self.A; f = torch.empty_like(B); c = torch.ones(E, T, device=X.device, dtype=X.dtype); p = self.pi.expand(E, -1)
        for t in range(T):
            p = torch.where(m[:, t, None], (p if t == 0 else p @ A) * B[:, t], p); s = torch.where(m[:, t], p.sum(1), torch.ones_like(p[:, 0])); p = p / s[:, None]; f[:, t] = p; c[:, t] = s
        g = torch.empty_like(B); r = torch.ones(E, self.K, device=X.device, dtype=X.dtype); xi = torch.zeros_like(A); g[:, -1] = f[:, -1]
        for t in range(T - 2, -1, -1):
            v = B[:, t + 1] * r / c[:, t + 1, None]; on = m[:, t + 1]
            xi += A * (f[on, t].T @ v[on]); r = torch.where(on[:, None], v @ A.T, r); g[:, t] = f[:, t] * r
        ll = ((torch.log(c) + bm[..., 0]) * m).sum() / m.sum()
        return g * m[..., None], xi, float(ll), f

    def fit(self, Z, EP, iters=60, device="cuda", verbose=False):
        from system2.place_graph import kmeans_torch
        self.fit_slow(Z, EP); S = self.slow(Z); dv = torch.device(device); X, m, idx = self._pad(S, EP, dv)
        # start: k-means on 25-frame averages (the arm moves on, the objects stay)
        k = 25; M = np.concatenate([np.stack([np.convolve(S[r][:, j], np.ones(k), "same") / np.convolve(np.ones(len(r)), np.ones(k), "same") for j in range(S.shape[1])], 1) if len(r) >= k else S[r] for r in idx])
        C, lab = kmeans_torch(M.astype(np.float32), self.K, seed=self.seed); R = np.concatenate(idx)
        self.C = torch.as_tensor(C, device=dv).double(); self._cov(torch.as_tensor(np.cov((S[R] - C[lab]).T), device=dv).double())
        K = self.K; self.A = torch.full((K, K), (1 - self.stay) / (K - 1), device=dv, dtype=torch.float64).fill_diagonal_(self.stay); self.pi = torch.full((K,), 1 / K, device=dv, dtype=torch.float64)
        self.ll = []
        for i in range(iters):
            g, xi, ll, _ = self._fb(X, m); self.ll.append(ll); w = g.sum((0, 1))
            self.C = torch.einsum("etk,etd->kd", g, X) / (w[:, None] + 1e-6)
            cov = (torch.einsum("et,etd,etf->df", m.double(), X, X) - (self.C.T * w) @ self.C) / w.sum(); self._cov(cov)
            a = xi + self.alpha; a = a / a.sum(1, keepdim=True); self.A = a; self.pi = (g[:, 0].sum(0) + self.alpha); self.pi = self.pi / self.pi.sum()
            if verbose and i % 10 == 9:
                print(f"   EM {i + 1}: ll {ll:.4f}, states used {(w > 25).sum().item()}", flush=True)
            if i > 10 and abs(self.ll[-1] - self.ll[-2]) < 1e-5:
                break
        self.n_frames = w.cpu().numpy(); self.A_np, self.pi_np = self.A.cpu().numpy(), self.pi.cpu().numpy()
        return self

    def _cov(self, cov):
        cov = (cov + cov.T) / 2 + 1e-3 * torch.eye(len(cov), device=cov.device, dtype=cov.dtype)
        self.cov = cov; self.Lw = torch.linalg.cholesky(torch.linalg.inv(cov))

    def decode(self, Z, EP, smooth=True):
        """state of every frame: smoothed (uses the whole episode) or filtered (only the past, as the agent)."""
        X, m, idx = self._pad(self.slow(Z), EP, self.C.device); g, _, ll, f = self._fb(X, m); s = (g if smooth else f).argmax(-1).cpu().numpy()
        out = np.empty(len(EP), int)
        for i, r in enumerate(idx):
            out[r] = s[i, :len(r)]
        return out, ll

    # ---------------------------------------------------------------- one agent
    def belief(self, z, p=None):
        """filter step: belief after seeing latent z, from the belief before (None = start)."""
        e = self._emit(torch.as_tensor(self.slow(z), device=self.C.device).double()).cpu().numpy(); b = np.exp(e - e.max())
        q = (self.pi_np if p is None else p @ self.A_np) * b
        return q / q.sum()
