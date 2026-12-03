"""Changes that can be combined (3 Dec 2026): a small dictionary of PERMANENT jumps of the latent, learned without labels.

Every demonstration is written as   x_t = x_start + sum_k [t >= tau_k] v_k + noise
with few jumps per demonstration, each used at most once, and the jump vectors v_k shared by all demonstrations. What comes
and goes (the arm) cannot be explained by permanent jumps, so it ends up in the noise, whose covariance sets the metric.
Fitted by turns: jump times given the vectors (greedy, one jump at a time, while a jump pays for itself), vectors given the
times (least squares), noise covariance from what is left.
A change = an entry of the dictionary. A situation = the SET of changes that have happened, so situations nobody
demonstrated can still be written down.
"""
from __future__ import annotations

import numpy as np


class ArmModel:
    """What the robot's own body does to the latent: x ~ phi(joints) @ B + (the rest of the world). Fitted on DIFFERENCES of moments
    a few steps apart, when the rest of the world is nearly always the same. Fitted on the frames themselves it would also
    learn "the arm is up there, so the cabinet is open"."""

    def __init__(self, n=3000, width=1.0, lags=(2, 5, 10), l2=3.0, seed=0):
        self.n, self.width, self.lags, self.l2, self.seed = n, width, lags, l2, seed

    def phi(self, q):
        import torch
        u = (torch.as_tensor(np.asarray(q), device=self.W.device).float() - self.m) / self.s
        return torch.cat([torch.cos(u @ self.W + self.b) * (2 / self.n) ** 0.5, 0.1 * u], 1)

    def fit(self, X, Q, EP, device="cuda"):
        import torch
        g = torch.Generator().manual_seed(self.seed); dq = Q.shape[1]; t = lambda a: torch.as_tensor(np.asarray(a), device=device).float()
        self.m, self.s = t(Q.mean(0)), t(Q.std(0) + 0.02); self.W, self.b = (torch.randn(dq, self.n, generator=g) / self.width).to(device), (2 * np.pi * torch.rand(self.n, generator=g)).to(device)
        H = torch.zeros(self.n + dq, self.n + dq, device=device, dtype=torch.float64); B = torch.zeros(self.n + dq, X.shape[1], device=device, dtype=torch.float64); x = t(X); F = self.phi(Q)
        for lag in self.lags:
            i = torch.as_tensor(np.flatnonzero(EP[lag:] == EP[:-lag]), device=device)
            for a in i.split(16384):
                d = (F[a + lag] - F[a]).double(); H += d.T @ d; B += d.T @ (x[a + lag] - x[a]).double()
        self.B = torch.linalg.solve(H + self.l2 * torch.eye(len(H), device=device, dtype=torch.float64), B).float()
        return self

    def __call__(self, Q):
        return (self.phi(Q) @ self.B).cpu().numpy()


class ChangeDictionary:
    def __init__(self, K=10, pen=0.02, d_pca=256, temper=0.05, min_seg=5, iters=30, seed=0):
        self.K, self.pen, self.d_pca, self.temper, self.min_seg, self.iters, self.seed = K, pen, d_pca, temper, min_seg, iters, seed

    def x(self, Z):
        return (np.asarray(Z, np.float32)[..., :self.d_pca] - self.mu) / self.sd

    def _times(self, X, V, pen):
        """jump times of one demonstration (whitened X, V); greedy forward selection with one round of re-placing"""
        n = len(X); R = X.copy(); J = {}; nv = (V ** 2).sum(1); left = np.arange(n, 0, -1)
        ok = np.zeros(n, bool); ok[self.min_seg: n - self.min_seg + 1] = True

        def best(ban):
            G = 2 * (R @ V.T)[::-1].cumsum(0)[::-1] - left[:, None] * nv                   # gain of adding v_k from t on
            G[~ok] = -np.inf; G[:, list(ban)] = -np.inf; t, k = np.unravel_index(G.argmax(), G.shape)
            return G[t, k], int(t), int(k)
        while len(J) < self.K:
            g, t, k = best(J)
            if g <= pen:
                break
            J[k] = t; R[t:] -= V[k]
            for k2 in list(J):                                          # the others may now fit better elsewhere
                R[J[k2]:] += V[k2]; t0 = J.pop(k2); G = 2 * (R @ V[k2])[::-1].cumsum()[::-1] - left * nv[k2]; G[~ok] = -np.inf; t = int(G.argmax())
                if G[t] > pen:
                    J[k2] = t; R[t:] -= V[k2]
        return J, R

    def fit(self, Z, EP, Q=None, verbose=False):
        Z = np.asarray(Z, np.float32)[:, :self.d_pca]; self.mu, self.sd = Z.mean(0), Z.std(0); X = self.x(Z).astype(np.float64)
        if Q is not None:                                           # joint positions: subtract what the arm alone does
            self.arm = ArmModel(seed=self.seed).fit(X, Q, EP); X = X - self.arm(Q); X -= X.mean(0)
        eps = np.unique(EP); rows = [np.flatnonzero(EP == e) for e in eps]; d = X.shape[1]; rng = np.random.default_rng(self.seed)
        x0 = np.mean([X[r[:5]].mean(0) for r in rows], 0)
        # start: differences between 15-frame averages 30 frames apart that are still there at the end of the demonstration
        D = []
        for r in rows:
            e = X[r[-15:]].mean(0)
            for t in range(20, len(r) - 20, 10):
                a, b = X[r[max(0, t - 15):t]].mean(0), X[r[t + 5:t + 20]].mean(0); v = b - a; c = (v @ (e - a)) / (v @ v)
                if c > 0.7:
                    D.append(v)
        D = np.array(D); cov = np.cov(np.concatenate([X[r] - np.stack([X[r][max(0, i - 15): i + 15].mean(0) for i in range(len(r))]) for r in rows[::4]]).T) + 0.02 * np.eye(d)
        from scipy.cluster.vq import kmeans2
        L = np.linalg.cholesky(np.linalg.inv(cov)); V = min((kmeans2(D @ L, self.K, minit="++", seed=int(rng.integers(1 << 30))) for _ in range(10)), key=lambda q: ((D @ L - q[0][q[1]]) ** 2).sum())[0] @ np.linalg.inv(L)
        self.hist = []
        for it in range(self.iters):
            L = np.linalg.cholesky(np.linalg.inv(cov)) * np.sqrt(self.temper); Vw = V @ L; pen = self.pen * np.mean([len(r) for r in rows]); self.J = []
            H = np.zeros((self.K + 1, self.K + 1)); B = np.zeros((self.K + 1, d)); S = np.zeros((d, d)); cost = 0
            for r in rows:
                J, R = self._times((X[r] - x0) @ L, Vw, pen); self.J.append(J); cost += (R ** 2).sum() + pen * len(J)
                P = np.zeros((len(r), self.K + 1)); P[:, -1] = 1
                for k, t in J.items():
                    P[t:, k] = 1
                H += P.T @ P; B += P.T @ X[r]
            W = np.linalg.solve(H + 5 * np.eye(self.K + 1), B + 5 * np.vstack([V, x0])); V, x0 = W[:-1], W[-1]
            for r, J in zip(rows, self.J):
                E = X[r] - x0
                for k, t in J.items():
                    E[t:] -= V[k]
                S += E.T @ E
            cov = S / len(X) + 0.02 * np.eye(d); used = np.bincount([k for J in self.J for k in J], minlength=self.K)
            self.hist.append(cost / len(X))
            if verbose and it % 10 == 9:
                print(f"   round {it + 1}: cost {self.hist[-1]:.3f}, jumps per demo {used.sum() / len(rows):.2f}, uses {used.tolist()}", flush=True)
            dead = np.flatnonzero(used < 0.01 * len(rows))
            if len(dead) and it < self.iters // 2:                       # restart an unused entry from a random observed jump
                V[dead] = D[rng.integers(len(D), size=len(dead))]
        self.V, self.x0, self.cov, self.eps, self.rows, self.used = V, x0, cov, eps, rows, used
        return self

    def done(self):
        """(frames, K) 0/1: which changes have happened at every fitted frame, by the fitted jump times"""
        P = np.zeros((sum(map(len, self.rows)), self.K), np.int8)
        for r, J in zip(self.rows, self.J):
            for k, t in J.items():
                P[r[t:], k] = 1
        return P
