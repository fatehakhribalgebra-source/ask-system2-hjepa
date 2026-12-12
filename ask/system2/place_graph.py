# Copied from system2/place_graph.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Place-Graph System 2 (v2), docs/design/math_approach.html section 14, first implementation (2 Dec 2026).

Every change of the design is a switch, so the ablation ladder v1 -> +B -> +A -> +C -> +D -> +regions -> +F runs
from one class (v1 itself is ask/system2/rgm_paper.py:PaperRGM, unchanged).

  B  dwell=True      runs of the same place collapse into one visit with a dwell time tau (semi-Markov); exits
                     compete only with exits. Off: raw place-to-place transitions incl. self-loops (v1 counting).
  A  planner='dijkstra'  cost c_ij = -log P(j|i) - log E[rho_ij] + lam * tau_i, no cut, no depth cap.
                     planner='bfs': v1's rule (edges with count > max/16 of the row, hop cost, depth <= 16).
  C  merge=True      fine k-means K0 = 256, then greedy Bayesian model reduction on outgoing Dirichlet rows of
                     nearby places; K* by held-out fine-state log-likelihood (comparable across K).
  D  rho=True        reflex success per edge, Beta(1 + succ, 1 + fail), updated only by real execution; failure =
                     dwell > tau + 2 sigma in the source place or landing outside the plan window.
                     Lived counts go to their own store a^e with weight w_e (data counts a^0 never change).
  regions            spectral communities of a + a^T; Dijkstra over regions, then over places to the exit place.
  F  hold='posterior'  keep the plan while the posterior mass on the plan window > theta and dwell is normal;
                     hold='timer': v1 (hold 4 ticks while the state is in the next 3 plan states).
  E  novelty W_ij = (1/a_ij - 1/a_i0)/2 is computed (explore() picks the most novel frontier); unused with a goal.

Observation model as v1: PCA-whitened (32-d) latent, q(s|z) ~ exp(-d^2 / tau_fit) over place centroids.
The reflex gets the REAL exemplar (data medoid) of the next place on the route.
"""
from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np
from scipy.special import gammaln


# ----------------------------------------------------------------------------- clustering (GPU if available)
def kmeans_torch(Y, k, iters=40, seed=0, batch=16384):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(Y, dtype=torch.float32, device=dev)
    C = X[torch.randperm(len(X), generator=g)[:k].to(dev)].clone()
    for _ in range(iters):
        lab = torch.cat([torch.cdist(X[i:i + batch], C).argmin(1) for i in range(0, len(X), batch)])
        S = torch.zeros_like(C).index_add_(0, lab, X)
        n = torch.bincount(lab, minlength=k).float()
        live = n > 0
        C[live] = S[live] / n[live, None]
    lab = torch.cat([torch.cdist(X[i:i + batch], C).argmin(1) for i in range(0, len(X), batch)])
    return C.cpu().numpy(), lab.cpu().numpy()


def dm_logml(n, alpha):
    """log marginal likelihood of count vector(s) n under a symmetric Dirichlet(alpha) prior (multinomial)."""
    n = np.asarray(n, np.float64)
    K = n.shape[-1]
    return (gammaln(K * alpha) - gammaln(K * alpha + n.sum(-1))
            + (gammaln(alpha + n) - gammaln(alpha)).sum(-1))


class PlaceGraph:
    def __init__(self, dwell=True, planner="dijkstra", merge=False, rho=False, regions=False, hold="timer",
                 K0=256, d_white=32, alpha0=0.1, lam=0.5, theta=0.5, w_e=0.5, n_regions=8, lookahead=1, seed=0):
        self.dwell, self.planner, self.merge, self.use_rho = dwell, planner, merge, rho
        self.use_regions, self.hold = regions, hold
        self.K0, self.d_white, self.alpha0, self.lam, self.theta, self.w_e = K0, d_white, alpha0, lam, theta, w_e
        self.n_regions, self.lookahead, self.seed = n_regions, lookahead, seed

    # ========================================================================= structure learning
    def fit(self, Z, EP, Z_dev=None, EP_dev=None, k_grid=(256, 192, 128, 96, 64, 48, 32)):
        Z = np.asarray(Z, np.float32)
        self.mean = Z.mean(0)
        ev, V = np.linalg.eigh(np.cov((Z - self.mean).T))
        self.proj = (V[:, ::-1][:, :self.d_white] / np.sqrt(ev[::-1][:self.d_white])).T.astype(np.float32)
        Y = self.white(Z)
        Cf, fine = kmeans_torch(Y, self.K0, seed=self.seed)
        self.Cf = Cf
        self.fine_tau = float(((Y - Cf[fine]) ** 2).sum(-1).mean())
        self.fine_labels = fine
        seqs = self._seqs(fine, EP)
        if self.merge:
            dev_seqs = self._seqs(self.fine_of(Z_dev), EP_dev) if Z_dev is not None else None
            groups, self.merge_curve = self._bmr_merge(seqs, dev_seqs, k_grid)
        else:
            groups, self.merge_curve = [[i] for i in range(self.K0)], None
        self._set_places(groups, Y, Z, fine)
        self.n0 = np.zeros((self.K, self.K))          # data counts (frozen prior)
        self.ne = np.zeros((self.K, self.K))          # lived counts
        dw = defaultdict(list)
        for s in seqs:
            p = self.f2p[s]
            for (i, d), (j, _) in zip(self._visits(p), self._visits(p)[1:]):
                self.n0[i, j] += 1
                dw[i].append(d)
        if not self.dwell:                              # v1 counting: every tick, self-loops included
            self.n0[:] = 0
            for s in seqs:
                p = self.f2p[s]
                np.add.at(self.n0, (p[:-1], p[1:]), 1)
        # dwell: Gamma-Poisson posterior mean of ticks per visit, and its spread
        self.tau_d = np.array([np.mean(dw[i]) if dw[i] else 1.0 for i in range(self.K)])
        self.sig_d = np.array([np.std(dw[i]) if len(dw[i]) > 1 else 1.0 for i in range(self.K)])
        self.succ = np.zeros((self.K, self.K)); self.fail = np.zeros((self.K, self.K))
        if self.use_regions:
            self._fit_regions()
        self.reset()
        return self

    @staticmethod
    def _seqs(lab, EP):
        return [lab[EP == e] for e in np.unique(EP)]

    @staticmethod
    def _visits(p):
        """run-length encoding: [(place, dwell ticks), ...]"""
        out = []
        for x in p:
            if out and out[-1][0] == x:
                out[-1][1] += 1
            else:
                out.append([int(x), 1])
        return out

    def white(self, Z):
        return (np.asarray(Z, np.float32) - self.mean) @ self.proj.T

    def fine_of(self, Z):
        Y = self.white(Z)
        return np.concatenate([((Y[i:i + 4096, None] - self.Cf[None]) ** 2).sum(-1).argmin(1) for i in range(0, len(Y), 4096)])

    # ------------------------------------------------------------------------- C: BMR merge
    def _fine_counts(self, seqs):
        N = np.zeros((self.K0, self.K0))
        for s in seqs:
            v = [x for x, _ in self._visits(s)] if self.dwell else list(s)
            np.add.at(N, (v[:-1], v[1:]), 1)
        return N

    def _heldout_ll(self, groups, N_tr, dev_seqs):
        """mean log p(s'_fine | s_fine) on dev transitions, through the place partition:
        P(place(s') | place(s)) * P(s' | place(s')) with Dirichlet smoothing; comparable across K."""
        K = len(groups)
        f2p = np.empty(self.K0, int)
        for g, mem in enumerate(groups):
            f2p[mem] = g
        P = np.zeros((K, K))
        np.add.at(P, (f2p[:, None].repeat(self.K0, 1), f2p[None, :].repeat(self.K0, 0)), N_tr)
        P = (P + self.alpha0) / (P + self.alpha0).sum(1, keepdims=True)
        occ = N_tr.sum(0) + N_tr.sum(1) + 1.0                     # fine-state occupancy within its place
        within = occ / np.bincount(f2p, weights=occ, minlength=K)[f2p]
        ll, n = 0.0, 0
        for s in dev_seqs:
            v = [x for x, _ in self._visits(s)] if self.dwell else list(s)
            for a, b in zip(v[:-1], v[1:]):
                ll += np.log(P[f2p[a], f2p[b]]) + np.log(within[b]); n += 1
        return ll / max(n, 1)

    def _bmr_merge(self, seqs, dev_seqs, k_grid):
        N = self._fine_counts(seqs)
        groups = [[i] for i in range(self.K0)]
        rows = N.copy()                                             # outgoing rows over FINE successors
        alive = list(range(self.K0))
        nn = np.argsort(((self.Cf[:, None] - self.Cf[None]) ** 2).sum(-1), 1)[:, 1:9]   # 8 nearest places
        cand = {(min(i, j), max(i, j)) for i in range(self.K0) for j in nn[i]}
        curve, snaps = [], {}
        target_ks = sorted(set(k for k in k_grid if k <= self.K0), reverse=True)

        def gain(a, b):
            return float(dm_logml(rows[a] + rows[b], self.alpha0) - dm_logml(rows[a], self.alpha0) - dm_logml(rows[b], self.alpha0))
        heap = [(-gain(a, b), a, b) for a, b in cand]
        heapq.heapify(heap)
        owner = {i: i for i in range(self.K0)}                      # group id per original index
        members = {i: [i] for i in range(self.K0)}
        K = self.K0
        if K in target_ks:
            snaps[K] = [list(m) for m in members.values()]
        while heap and K > min(target_ks):
            g, a, b = heapq.heappop(heap)
            if a not in members or b not in members:
                continue
            if -g != gain(a, b):                                    # stale entry
                heapq.heappush(heap, (-gain(a, b), a, b)); continue
            if -g < 0 and K <= max(target_ks):                      # BMR says keep them apart: stop merging
                break
            members[a] += members.pop(b)
            rows[a] += rows[b]
            K -= 1
            # new candidate pairs: neighbours of the merged group's members
            neigh = {owner_find for x in members[a] for y in nn[x] for owner_find in [self._find(members, y)] if owner_find is not None and owner_find != a}
            for c in neigh:
                heapq.heappush(heap, (-gain(a, c), min(a, c), max(a, c)))
            if K in target_ks:
                snaps[K] = [list(m) for m in members.values()]
        if K not in snaps:
            snaps[K] = [list(m) for m in members.values()]
        if dev_seqs is None:
            return snaps[K], None
        for k, grp in sorted(snaps.items(), reverse=True):
            curve.append((k, self._heldout_ll(grp, N, dev_seqs)))
        best = max(curve, key=lambda t: t[1])[0]
        return snaps[best], curve

    @staticmethod
    def _find(members, y):
        for g, m in members.items():
            if y in m:
                return g
        return None

    # -------------------------------------------------------------------------
    def _set_places(self, groups, Y, Z, fine):
        self.K = len(groups)
        self.f2p = np.empty(self.K0, int)
        for g, mem in enumerate(groups):
            self.f2p[mem] = g
        lab = self.f2p[fine]
        self.labels = lab
        # place centroid = mean of its fine centroids weighted by occupancy; observation model over FINE centroids
        self.ex_idx = np.zeros(self.K, int)                          # data index of each place's medoid
        for g in range(self.K):
            idx = np.flatnonzero(lab == g)
            if not len(idx):
                self.ex_idx[g] = 0; continue
            c = Y[idx].mean(0)
            self.ex_idx[g] = idx[((Y[idx] - c) ** 2).sum(-1).argmin()]

    def posterior(self, z):
        """q(place | z): soft assignment to fine centroids, summed within places."""
        d2 = ((self.Cf - self.white(z)[None]) ** 2).sum(-1)
        q = np.exp(-(d2 - d2.min()) / self.fine_tau)
        qp = np.bincount(self.f2p, weights=q, minlength=self.K)
        return qp / qp.sum()

    def goal_places(self, zg, mass=0.5):
        q = self.posterior(zg)
        o = np.argsort(-q)
        return set(o[: int(np.searchsorted(np.cumsum(q[o]), mass)) + 1].tolist())

    # ========================================================================= evidence -> costs
    def counts(self):
        return self.alpha0 + self.n0 + self.w_e * self.ne

    def P(self):
        a = self.counts()
        if self.dwell:
            np.fill_diagonal(a, 0.0)                                # exits compete only with exits
        return a / a.sum(1, keepdims=True)

    def rho_mean(self):
        return (1 + self.succ) / (2 + self.succ + self.fail)

    def edge_cost(self):
        c = -np.log(np.maximum(self.P(), 1e-12))
        if self.use_rho:
            c = c - np.log(self.rho_mean())
        if self.dwell:
            c = c + self.lam * self.tau_d[:, None]
        np.fill_diagonal(c, np.inf)
        # edges never observed (only the alpha0 prior) are not routes
        c[self.n0 + self.ne <= 0] = np.inf
        return c

    def novelty(self):
        a = self.counts()
        return 0.5 * (1 / a - 1 / a.sum(1, keepdims=True))

    # ========================================================================= planners
    def _dijkstra_to(self, cost, goals, allowed=None):
        """distance-to-goal and next hop for every node (reverse Dijkstra)."""
        K = len(cost)
        dist = np.full(K, np.inf); nxt = np.full(K, -1)
        h = []
        for g in goals:
            if allowed is None or g in allowed:
                dist[g] = 0; heapq.heappush(h, (0.0, g))
        while h:
            d, j = heapq.heappop(h)
            if d > dist[j]:
                continue
            for i in np.flatnonzero(np.isfinite(cost[:, j])):
                if allowed is not None and i not in allowed:
                    continue
                nd = d + cost[i, j]
                if nd < dist[i]:
                    dist[i], nxt[i] = nd, j
                    heapq.heappush(h, (nd, i))
        return dist, nxt

    def _bfs_to(self, goals, thresh=1 / 16, depth=16):
        n = self.counts() - self.alpha0
        K = len(n)
        allowed = n > n.max(1, keepdims=True) * thresh
        dist = np.full(K, np.inf); nxt = np.full(K, -1)
        for g in goals:
            dist[g] = 0
        frontier = list(goals)
        for d in range(1, depth + 1):
            new = []
            for j in frontier:
                for i in np.flatnonzero(allowed[:, j]):
                    if i != j and not np.isfinite(dist[i]):
                        dist[i], nxt[i] = d, j; new.append(i)
            if not new:
                break
            frontier = new
        return dist, nxt

    def _route(self, s, goals):
        if self.planner == "bfs":
            dist, nxt = self._bfs_to(goals)
        else:
            cost = self.edge_cost()
            if self.use_regions:
                return self._route_regions(s, goals, cost)
            dist, nxt = self._dijkstra_to(cost, goals)
        return self._unroll(s, dist, nxt, goals)

    @staticmethod
    def _unroll(s, dist, nxt, goals, cap=128):
        if not np.isfinite(dist[s]):
            return None
        r = [s]
        while r[-1] not in goals and len(r) < cap:
            r.append(int(nxt[r[-1]]))
        return r

    # ------------------------------------------------------------------------- regions
    def _fit_regions(self):
        from scipy.sparse.csgraph import laplacian
        A = self.n0 + self.n0.T
        np.fill_diagonal(A, 0)
        L = laplacian(A, normed=True)
        ev, V = np.linalg.eigh(L)
        E = V[:, :self.n_regions]
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
        from ask.system2.rgm_paper import kmeans
        C = kmeans(E, self.n_regions, seed=self.seed)
        self.region = ((E[:, None] - C[None]) ** 2).sum(-1).argmin(1)

    def _route_regions(self, s, goals, cost):
        R = self.region
        rs, rg = R[s], {R[g] for g in goals}
        if rs in rg:                                                # same region: plain place route
            dist, nxt = self._dijkstra_to(cost, goals, allowed=set(np.flatnonzero(R == rs)) | set(goals))
            r = self._unroll(s, dist, nxt, goals)
            if r is not None:
                return r
        # region graph: cost = cheapest boundary edge between regions
        nr = self.n_regions
        rc = np.full((nr, nr), np.inf); exit_edge = {}
        I, J = np.nonzero(np.isfinite(cost))
        for i, j in zip(I, J):
            a, b = R[i], R[j]
            if a != b and cost[i, j] < rc[a, b]:
                rc[a, b] = cost[i, j]; exit_edge[(a, b)] = (i, j)
        dist_r, nxt_r = self._dijkstra_to(rc, rg)
        if not np.isfinite(dist_r[rs]):
            dist, nxt = self._dijkstra_to(cost, goals)              # fall back to the flat graph
            return self._unroll(s, dist, nxt, goals)
        rn = int(nxt_r[rs])
        ex, en = exit_edge[(rs, rn)]                                # exit place in this region, entry in the next
        inside = set(np.flatnonzero(R == rs))
        dist, nxt = self._dijkstra_to(cost, {ex}, allowed=inside)
        r = self._unroll(s, dist, nxt, {ex})
        if r is None:
            dist, nxt = self._dijkstra_to(cost, goals)
            return self._unroll(s, dist, nxt, goals)
        return r + [en]

    # ========================================================================= acting (one instance per episode)
    def reset(self):
        self.plan, self.ptr, self.since = None, 0, 0
        self.cur, self.cur_dwell, self.src, self.target, self.hop = None, 0, None, None, None
        self.stats = dict(replans=0, kept=0, no_path=0, rho_succ=0, rho_fail=0)

    def _record_edge(self, i, j, ok):
        if not self.use_rho or i is None or j is None or i == j:
            return
        if ok:
            self.succ[i, j] += 1; self.stats["rho_succ"] += 1
        else:
            self.fail[i, j] += 1; self.stats["rho_fail"] += 1

    def step(self, z, zg, learn=True):
        """one System-2 tick (one model step). Returns (data index of the exemplar to reach, info) or (None, info)."""
        q = self.posterior(z)
        s = int(q.argmax())
        goals = self.goal_places(zg)
        # ---- bookkeeping of visits, dwell and reflex outcome (D)
        if s == self.cur:
            self.cur_dwell += 1
        else:
            if self.cur is not None and learn:
                self.ne[self.cur, s] += 1                           # lived store
                if self.target is not None and self.src == self.cur:
                    # one outcome per attempt, as designed: landing on the plan window is a success (the ball often
                    # skips the next place within one model step), outside it a failure. Until 3 Dec anything but the
                    # exact target counted as a failure, and most were counted twice (1 success : 94 failures).
                    # With lookahead > 1 the outcome belongs to the route's next link (hop): cur -> target is often no link.
                    window = self.plan[self.ptr:self.ptr + 2 + self.lookahead] if self.plan is not None else [self.target]
                    self._record_edge(self.cur, self.hop, s in window)
            self.cur, self.cur_dwell = s, 1
        if s in goals:
            return None, dict(reason="at_goal", s=s)
        overdue = self.cur_dwell > self.tau_d[s] + 2 * self.sig_d[s] + 1
        if overdue and self.target is not None and self.src == s:
            self._record_edge(s, self.hop, False)
            self.plan = None
        # ---- keep or replan (F)
        keep = False
        if self.plan is not None:
            self.since += 1
            window = self.plan[self.ptr:self.ptr + 3]
            if self.hold == "timer":
                if self.since < 4 and s in window:
                    keep = True
            else:
                mass = float(q[list(set(window))].sum())
                if mass > self.theta and not overdue:
                    keep = True
            if keep and s in window:
                self.ptr += window.index(s)
            elif keep:                                              # posterior on plan but argmax off: keep pointer
                pass
        if not keep:
            r = self._route(s, goals)
            if r is None:
                self.stats["no_path"] += 1
                self.plan, self.target = None, None
                return None, dict(reason="no_path", s=s)
            self.plan, self.ptr, self.since = r, 0, 0
            self.stats["replans"] += 1
        else:
            self.stats["kept"] += 1
        ahead = [x for x in self.plan[self.ptr + 1:] if x != s]
        if not ahead:
            self.plan = None
            return None, dict(reason="plan_end", s=s)
        t = ahead[min(self.lookahead, len(ahead)) - 1]
        self.src, self.target, self.hop = s, t, ahead[0]
        return int(self.ex_idx[t]), dict(s=s, target=t, plan_len=len(self.plan), kept=keep)

    def explore(self, s, budget=32):
        """E: with no goal, aim for the most novel reachable place (frontier) within budget."""
        W = self.novelty()
        dist, _ = self._dijkstra_to(self.edge_cost().T, {s})       # forward distances from s
        score = np.where(np.isfinite(dist) & (dist <= budget), W.max(1), -np.inf)
        return int(score.argmax())
