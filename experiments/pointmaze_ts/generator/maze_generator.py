"""Maze generator, first test (7 Dec 2026). The design of everything_in_drawings.html, C4-C8, built as drawn:

  2,000 mazes -> walk in each -> long_f05 latents -> one codebook for all mazes (nearest of K centroids) -> code walks
  -> a next-code model trained like an LLM (the maze generator).
  The codebook is made as the place graph makes places (32-number whitened view, fine k-means, Bayesian model reduction,
  K chosen by held-out likelihood); K is not fixed by hand.

In use (not built here yet): the real walk is the prompt, several continuations are counted into B as this maze's prior,
and where they disagree EFE sends the agent to look. Before that loop, three checks on the 40 unseen random mazes:

  1 predict  next-code log-loss and top-1 against: training-code frequencies, bigram counts from the training walks, and
             counting inside this walk (backed off to the bigram), as a Dirichlet map would
  2 fade     what the generator still does not know about THIS maze: its loss minus the loss of an oracle that knows the
             walls (the oracle's only uncertainty is which way the random walker turns), and the disagreement between N
             sampled continuations (generator minus oracle), against the length of the prompt. C7 says: high early, falling
  3 where    the same, split by whether the true next place was already visited in the walk

Walks: one step = to a random open neighbouring cell (a random walk on the cell graph), the ball drawn in the middle of
the cell (-0.2, see the handoff traps) with a small random offset and speed. Each free cell is rendered J times; a step
picks one of the J at random, so the same place can give different codes. The proprio input (position and speed) goes
into the latent as in all our runs ("body sense"; say so in the paper).
The true walls are used only to mark the checks (the oracle). The generator never sees them.

python experiments/pointmaze_ts/generator/maze_generator.py cells [--K0 2048] -> data/generator/cells.npz (+ latents_long_f05.npz), results/.../codes.json
python experiments/pointmaze_ts/generator/maze_generator.py train             -> data/generator/gen.pt
python experiments/pointmaze_ts/generator/maze_generator.py check             -> results/pointmaze_ts/generator/check.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.pointmaze_ts.many_mazes import ORIGINAL, Sim, grid_of, held_out, key, random_maze

DATA, OUT = ROOT / "data" / "generator", ROOT / "results" / "pointmaze_ts" / "generator"
MID, J, L = -0.2, 3, 64                       # middle of a corridor | renders per free cell | walk length = context
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


fam = lambda a: ("" if getattr(a, "family", "random") == "random" else f"_{a.family}") + ("_play" if getattr(a, "renders", "centre") == "play" else "")
tag = lambda a: a.view + fam(a)


# ---------------------------------------------------------------------------------------------------------- mazes
def corridor_maze(rng):
    """a maze with rules: one-wide corridors carved as a tree (randomised depth-first growth over the 6 x 6 inner cells; a wall
    cell may be opened only if the open cell it grows from is its only open neighbour), so there are no loops, no open
    2 x 2 blocks, and every open cell has walls where the tree does not continue. Same 8 x 8 grid and simulator as random_maze."""
    w = np.ones((8, 8), bool); s = (int(rng.integers(1, 7)), int(rng.integers(1, 7))); w[s] = False; stack = [s]
    while stack:
        x, y = stack[-1]
        nb = [(x + dx, y + dy) for dx, dy in DIRS if 1 <= x + dx <= 6 and 1 <= y + dy <= 6 and w[x + dx, y + dy]]
        nb = [(a, b) for a, b in nb if sum(not w[a + dx, b + dy] for dx, dy in DIRS) == 1]
        if nb:
            n = nb[int(rng.integers(len(nb)))]; w[n] = False; stack.append(n)
        else:
            stack.pop()
    return w


def train_mazes(n=2000, seed=0, family="random"):
    """random: the same 2,000 mazes as many_mazes.py --mazes 2000 --split train (long_f05 was trained on them).
    corridor: 2,000 corridor mazes (seed 0), none equal to a held-out one."""
    if family == "corridor":
        rng = np.random.default_rng(seed); bad = {key(w) for w in test_mazes("corridor")[1]}; out, seen = [], set()
        while len(out) < n:
            w = corridor_maze(rng)
            if key(w) not in bad and key(w) not in seen:
                seen.add(key(w)); out.append(w)
        return out
    rng = np.random.default_rng(seed)
    bad = {key(w) for w in held_out().values()}
    mazes = [grid_of(ORIGINAL)]; seen = {key(mazes[0])}
    while len(mazes) < n:
        w = random_maze(rng)
        if key(w) not in bad and key(w) not in seen:
            seen.add(key(w)); mazes.append(w)
    return mazes


def test_mazes(family="random"):
    if family == "corridor":                                                      # 40 held-out corridor mazes, their own seed
        rng = np.random.default_rng(424242); out, seen = [], set()
        while len(out) < 40:
            w = corridor_maze(rng)
            if key(w) not in seen:
                seen.add(key(w)); out.append(w)
        return [f"rand{i:02d}" for i in range(40)], out                           # named rand* so the checks pick all 40
    H = held_out()
    return list(H), list(H.values())


HOP = 0.17                                                                       # play_world.py: push and brake that moves one cell


def arrival(sim, w, c, rng, tries=20):
    """a state of the ball in cell c as play really leaves it (renders='play', 7 Dec): it got there by a push-and-brake hop
    from an open neighbour, or it pushed into a wall from c and stayed. The hop starts from its source cell's middle with
    a little offset and speed; the end state (position AND leftover speed) is kept if it lies in c."""
    opts = [(np.array(c) - d, k) for k, d in enumerate(np.array(DIRS)) if not w[tuple(np.array(c) - d)]] + \
           [(np.array(c), k) for k, d in enumerate(np.array(DIRS)) if w[tuple(np.array(c) + d)]]
    for _ in range(tries):
        src, k = opts[int(rng.integers(len(opts)))]
        u = HOP * np.array(DIRS[k], float); acts = np.repeat(np.stack([u, u, -u, -u]), 5, 0)
        s = sim.rollout(np.r_[src + MID + rng.uniform(-0.1, 0.1, 2), rng.uniform(-0.3, 0.3, 2)], acts)[-1]
        if tuple(np.round(s[:2] - MID).astype(int)) == tuple(c):
            return s
    return np.r_[np.array(c) + MID, 0.0, 0.0]


# ---------------------------------------------------------------------------------------------------------- stage 1: cells -> latents -> codes
def stage_cells(a):
    import torch
    sim = Sim()                                                                  # the renderer before World() (handoff trap)
    from experiments.pointmaze_ts.eval_s2 import load_many
    from experiments.pointmaze_ts.ts_world import World
    W = World(); load_many(W, a.wm)
    lat = DATA / f"latents_{a.wm}{fam(a)}.npz"
    if lat.exists():
        S = dict(np.load(lat))
        print(f"latents from {lat.name}", flush=True)
    else:
        rng = np.random.default_rng(1); S = {}; t0 = time.time()
        for split, mazes in (("train", train_mazes(family=a.family)), ("test", test_mazes(a.family)[1])):
            rec, Z, im, st = [], [], [], []
            for i, w in enumerate(mazes):
                sim.set_maze(w)
                for c in np.argwhere(~w):
                    for j in range(J):
                        s = arrival(sim, w, c, rng) if a.renders == "play" else np.r_[c + MID + rng.uniform(-0.15, 0.15, 2), rng.uniform(-0.3, 0.3, 2)]
                        im.append(sim.image(s[:2])); st.append(s); rec.append((i, c[0], c[1], j))
                if len(im) >= 1024 or i == len(mazes) - 1:
                    x = np.stack(im)
                    if not Z:
                        assert x.std() > 5, "black frames"
                    Z.append(W.encode_frames(x, np.stack(st).astype(np.float32)).astype(np.float16)); im, st = [], []
                if (i + 1) % 200 == 0:
                    print(f"  {split}: mazes {i + 1}/{len(mazes)}  {len(rec) / (time.time() - t0):.0f} frames/s", flush=True)
            S[f"{split}_rec"], S[f"{split}_z"] = np.array(rec, np.int16), np.concatenate(Z)
        DATA.mkdir(parents=True, exist_ok=True); np.savez(lat, **S)
        print(f"saved {lat.name}: {len(S['train_z'])} + {len(S['test_z'])} latents, {time.time() - t0:.0f} s", flush=True)

    # one codebook for all mazes, made as the place graph makes its places (system2/place_graph.py, ladder step C):
    # the 32-number whitened view of the latent, fine k-means K0, then greedy Bayesian model reduction on the outgoing
    # Dirichlet rows of nearby codes; the number of codes K* is the one with the best held-out likelihood of fine codes
    # (comparable across K) on walks through 100 training mazes the merge never saw (1900-1999).
    from system2.place_graph import dm_logml, kmeans_torch
    # view: 'white32' = the place graph's 32-number whitened view (7 Dec, first run: codes became nearly one maze each,
    # because whitening gives the maze-layout directions as much weight as the ball); 'raw' = the latent itself, nearest
    # centroid in plain distance as C8 draws it (81 % of the latent's variance is within a maze, i.e. where the ball is)
    if a.view == "places":
        return place_codes(a, S)
    Ztr = S["train_z"].astype(np.float32); mean = Ztr.mean(0)
    if a.view == "white32":
        ev, V = np.linalg.eigh(np.cov((Ztr - mean).T)); proj = (V[:, ::-1][:, :32] / np.sqrt(ev[::-1][:32])).T.astype(np.float32)
    else:
        proj = np.eye(Ztr.shape[1], dtype=np.float32)
    white = lambda q: (np.asarray(q, np.float32) - mean) @ proj.T
    Cf, fine_tr = kmeans_torch(white(Ztr), a.K0, seed=0)
    sqC = (Cf ** 2).sum(1)
    fine_of = lambda q: np.concatenate([(sqC[None] - 2 * white(q[i:i + 2048]) @ Cf.T).argmin(1) for i in range(0, len(q), 2048)])
    fine_te = fine_of(S["test_z"])
    rec = S["train_rec"].astype(np.int64); G = [Graph(rec, fine_tr, m) for m in range(int(rec[:, 0].max()) + 1)]
    Wtr, _, _ = make_walks(G[:1900], a.count_walks, 10); Wdv, _, _ = make_walks(G[1900:], 16, 11)
    groups, curve = bmr_codes(Wtr, Wdv, Cf, a.K0, alpha0=0.1)
    f2c = np.empty(a.K0, np.int64)
    for k, mem in enumerate(groups):
        f2c[mem] = k
    K = len(groups); tr, te = f2c[fine_tr], f2c[fine_te]
    Y = white(Ztr); ex = np.full(K, -1)
    for k in range(K):
        idx = np.flatnonzero(tr == k)
        if len(idx):
            ex[k] = idx[((Y[idx] - Y[idx].mean(0)) ** 2).sum(-1).argmin()]                     # the real exemplar (data medoid) of each code
    np.savez(DATA / f"cells_{tag(a)}.npz", K=K, mean=mean, proj=proj, fine_centroids=Cf, fine_to_code=f2c, exemplar=ex,
             train_rec=S["train_rec"], train_code=tr.astype(np.int32), test_rec=S["test_rec"], test_code=te.astype(np.int32))

    # what a code means: how many mazes share it, how many places of one maze share one code
    per_code = np.bincount(np.unique(np.c_[tr, rec[:, 0]], axis=0)[:, 0], minlength=K)
    cells_of = {}
    for (m, x, y, j), c in zip(rec, tr):
        cells_of.setdefault((int(m), int(c)), set()).add((int(x), int(y)))
    info = dict(view=a.view, K0=a.K0, K=K, heldout_curve=[(int(k), round(float(v), 4)) for k, v in curve], mazes_per_code_median=float(np.median(per_code)),
                places_per_code_in_one_maze=round(float(np.mean([len(v) for v in cells_of.values()])), 2),
                share_of_places_with_own_code=round(float(np.mean([len(v) == 1 for v in cells_of.values()])), 3),
                train_latents=int(len(tr)), test_latents=int(len(te)))
    print("CODES", json.dumps(info), flush=True)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"codes_{tag(a)}.json").write_text(json.dumps(info, indent=1))


def place_codes(a, S):
    """view 'places' (user, 7 Dec): the codes ARE System 2's places, made exactly as system2/place_graph.PlaceGraph makes
    them (32-number whitened view, fine k-means K0 = 256, BMR merge on dwell-collapsed visits, K by held-out likelihood
    from 256..32), fitted on walks over the STATES (the cell renders; no hops) of training mazes 0-1899, held-out on
    1900-1999. One set of places for all mazes."""
    from system2.place_graph import PlaceGraph
    Ztr, rec = S["train_z"].astype(np.float32), S["train_rec"].astype(np.int64)
    G = [Graph(rec, np.arange(len(rec)), m) for m in range(int(rec[:, 0].max()) + 1)]         # codes hold row numbers here
    Wtr, _, _ = make_walks(G[:1900], 2, 10); Wdv, _, _ = make_walks(G[1900:], 4, 11)
    pg = PlaceGraph(dwell=True, merge=True).fit(Ztr[Wtr.ravel()], np.repeat(np.arange(len(Wtr)), Wtr.shape[1]),
                                                Ztr[Wdv.ravel()], np.repeat(np.arange(len(Wdv)), Wdv.shape[1]))
    tr, te = pg.f2p[pg.fine_of(Ztr)], pg.f2p[pg.fine_of(S["test_z"].astype(np.float32))]; K = pg.K
    Y = pg.white(Ztr); ex = np.full(K, -1)
    for k in range(K):
        idx = np.flatnonzero(tr == k)
        if len(idx):
            ex[k] = idx[((Y[idx] - Y[idx].mean(0)) ** 2).sum(-1).argmin()]
    np.savez(DATA / f"cells_{tag(a)}.npz", K=K, mean=pg.mean, proj=pg.proj, fine_centroids=pg.Cf, fine_to_code=pg.f2p, exemplar=ex,
             train_rec=S["train_rec"], train_code=tr.astype(np.int32), test_rec=S["test_rec"], test_code=te.astype(np.int32))
    cells_of = {}
    for (m, x, y, j), c in zip(rec, tr):
        cells_of.setdefault((int(m), int(c)), set()).add((int(x), int(y)))
    codes_of_cell = {}
    for (m, x, y, j), c in zip(rec, tr):
        codes_of_cell.setdefault((int(m), int(x), int(y)), set()).add(int(c))
    info = dict(view="places", K0=256, K=int(K), heldout_curve=[(int(k), round(float(v), 4)) for k, v in (pg.merge_curve or [])],
                places_per_code_in_one_maze=round(float(np.mean([len(v) for v in cells_of.values()])), 2),
                codes_per_cell=round(float(np.mean([len(v) for v in codes_of_cell.values()])), 2))
    print("CODES", json.dumps(info), flush=True)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"codes_{tag(a)}.json").write_text(json.dumps(info, indent=1))


def bmr_codes(Wtr, Wdv, Cf, K0, alpha0=0.1, grid=(16384, 12288, 8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256, 192, 128, 96, 64)):
    """place_graph.PlaceGraph._bmr_merge on code walks: runs of one fine code count as one visit (exits compete only with
    exits), merge the pair of nearby codes whose outgoing rows are best explained as one (Dirichlet log evidence), keep a
    snapshot at every K of the grid, return the snapshot with the best held-out log-likelihood of fine codes."""
    import heapq
    from system2.place_graph import dm_logml
    visits =lambda s: [int(x) for i, x in enumerate(s) if i == 0 or x != s[i - 1]]
    N = np.zeros((K0, K0))
    for s in Wtr:
        v = visits(s); np.add.at(N, (v[:-1], v[1:]), 1)
    rows = N.copy(); members = {i: [i] for i in range(K0)}; owner = np.arange(K0)
    sq = (Cf ** 2).sum(1); nn = np.concatenate([np.argsort(sq[i:i + 1024, None] + sq[None] - 2 * Cf[i:i + 1024] @ Cf.T, 1)[:, 1:9] for i in range(0, K0, 1024)])
    gain = lambda x, y: float(dm_logml(rows[x] + rows[y], alpha0) - dm_logml(rows[x], alpha0) - dm_logml(rows[y], alpha0))
    heap = [(-gain(x, y), x, y) for x, y in {(min(i, j), max(i, j)) for i in range(K0) for j in nn[i]}]; heapq.heapify(heap)
    targets = sorted({k for k in grid if k <= K0} | {K0}, reverse=True); snaps, K = {K0: [[i] for i in range(K0)]}, K0
    while heap and K > min(targets):
        g, x, y = heapq.heappop(heap)
        if x not in members or y not in members:
            continue
        if -g != gain(x, y):
            heapq.heappush(heap, (-gain(x, y), x, y)); continue
        if -g < 0:                                                                            # BMR says keep them apart: stop merging
            break
        members[x] += members.pop(y); rows[x] += rows[y]; owner[members[x]] = x; K -= 1
        for c in {int(owner[q]) for m in members[x] for q in nn[m]} - {x}:
            heapq.heappush(heap, (-gain(x, c), min(x, c), max(x, c)))
        if K in targets:
            snaps[K] = [list(m) for m in members.values()]
    snaps.setdefault(K, [list(m) for m in members.values()])
    import scipy.sparse as sp
    dv_pairs = np.array([(a_, b_) for s in Wdv for a_, b_ in zip(visits(s)[:-1], visits(s)[1:])])

    def heldout(groups):
        """place_graph.PlaceGraph._heldout_ll, sparse: mean log P(code(s') | code(s)) P(s' | code(s')) on held-out visits"""
        f2p = np.empty(K0, np.int64)
        for g_, mem in enumerate(groups):
            f2p[mem] = g_
        Kk = len(groups); M = sp.csr_matrix((np.ones(K0), (np.arange(K0), f2p)), shape=(K0, Kk))
        P = (M.T @ sp.csr_matrix(N) @ M).toarray() + alpha0; P /= P.sum(1, keepdims=True)
        occ = N.sum(0) + N.sum(1) + 1.0; within = occ / np.bincount(f2p, weights=occ, minlength=Kk)[f2p]
        a_, b_ = dv_pairs[:, 0], dv_pairs[:, 1]
        return float(np.mean(np.log(P[f2p[a_], f2p[b_]]) + np.log(within[b_])))
    curve = [(k, heldout(grp)) for k, grp in sorted(snaps.items(), reverse=True)]
    best = max(curve, key=lambda t: t[1])[0]
    print("held-out log-likelihood by number of codes:", [(k, round(v, 3)) for k, v in curve], "-> K =", best, flush=True)
    return snaps[best], curve


# ---------------------------------------------------------------------------------------------------------- walks
class Graph:
    """one maze: free cells, their open neighbours, and the J codes of each cell"""

    def __init__(self, rec, code, maze):
        q = rec[:, 0] == maze; r, c = rec[q], code[q]
        self.cells = sorted({(int(x), int(y)) for _, x, y, _ in r}); ix = {p: i for i, p in enumerate(self.cells)}
        self.codes = np.zeros((len(self.cells), J), np.int64)
        for (_, x, y, j), k in zip(r, c):
            self.codes[ix[(int(x), int(y))], int(j)] = k
        self.nb = [[ix[(x + dx, y + dy)] for dx, dy in DIRS if (x + dx, y + dy) in ix] for x, y in self.cells]

    def walk(self, rng, n=L):
        p = [int(rng.integers(len(self.cells)))]
        for _ in range(n - 1):
            nb = self.nb[p[-1]]; p.append(nb[int(rng.integers(len(nb)))])
        p = np.array(p); return self.codes[p, rng.integers(J, size=n)], p


def graphs(cells, split):
    rec, code = cells[f"{split}_rec"].astype(np.int64), cells[f"{split}_code"].astype(np.int64)
    return [Graph(rec, code, m) for m in range(int(rec[:, 0].max()) + 1)]


def make_walks(G, per, seed):
    rng = np.random.default_rng(seed); T, P, M = [], [], []
    for m, g in enumerate(G):
        for _ in range(per):
            t, p = g.walk(rng); T.append(t); P.append(p); M.append(m)
    return np.array(T), np.array(P), np.array(M)


# ---------------------------------------------------------------------------------------------------------- the generator
def model(V, d=256, layers=4, heads=4):
    import torch
    import torch.nn as nn

    class Gen(nn.Module):
        """next-code model, like a small GPT; token V = start of walk"""

        def __init__(s):
            super().__init__()
            s.tok, s.pos = nn.Embedding(V + 1, d), nn.Embedding(L + 1, d)
            s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True), layers)
            s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, V)

        def forward(s, x):
            T = x.shape[1]; m = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
            return s.head(s.ln(s.tr(s.tok(x) + s.pos(torch.arange(T, device=x.device)), mask=m, is_causal=True)))

    return Gen()


def with_start(x, V):
    import torch
    return torch.cat([torch.full((len(x), 1), V, dtype=x.dtype, device=x.device), x], 1)


def stage_train(a):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0); dv = torch.device("cuda")
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); a.K = int(cells["K"]); G = graphs(cells, "train")
    dev = list(range(1900, 2000))                                                    # 100 training mazes held back to watch training
    Ttr, _, Mtr = make_walks(G[:1900], a.walks, 0); Tdv, _, _ = make_walks([G[i] for i in dev], 20, 1)
    print(f"walks: {len(Ttr)} train, {len(Tdv)} dev, {Ttr.size / 1e6:.1f} M codes", flush=True)
    Ttr, Tdv = torch.as_tensor(Ttr, device=dv), torch.as_tensor(Tdv, device=dv)
    net = model(a.K).to(dv); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    hist, t0, best = [], time.time(), (np.inf, None)
    for s in range(1, a.steps + 1):
        x = Ttr[torch.randint(len(Ttr), (a.batch,), device=dv)]
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(net(with_start(x[:, :-1], a.K)).flatten(0, 1).float(), x.flatten())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if s % 1000 == 0 or s == a.steps:
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                dl = F.cross_entropy(net(with_start(Tdv[:, :-1], a.K)).flatten(0, 1).float(), Tdv.flatten()).item()
            net.train(); hist.append(dict(step=s, train=round(loss.item(), 4), dev=round(dl, 4)))
            if dl < best[0]:                                                          # keep the weights that do best on the held-back TRAINING mazes
                best = (dl, {k: v.detach().clone() for k, v in net.state_dict().items()}, s)
            print(f"  step {s}: train {loss.item():.3f}  dev mazes {dl:.3f}  {time.time() - t0:.0f} s", flush=True)
    print(f"kept step {best[2]} (dev {best[0]:.3f})", flush=True)
    torch.save(dict(model=best[1], step=best[2], K=a.K, hist=hist, args=vars(a)), DATA / f"gen_{tag(a)}.pt")


# ---------------------------------------------------------------------------------------------------------- checks
def stage_check(a):
    import torch
    torch.manual_seed(0); dv = torch.device("cuda")
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = a.K = int(cells["K"]); names, _ = test_mazes(a.family)
    Gtr, Gte = graphs(cells, "train"), graphs(cells, "test")
    sel = [i for i, n in enumerate(names) if n.startswith("rand")]
    net = model(K).to(dv); net.load_state_dict(torch.load(DATA / f"gen_{tag(a)}.pt", map_location=dv)["model"]); net.eval()

    # counting baselines from the training walks (the same walks the generator learned from)
    Ttr, _, _ = make_walks(Gtr[:1900], a.walks, 0)
    uni = np.bincount(Ttr.ravel(), minlength=K) + 1.0; uni /= uni.sum()
    big = np.full((K, K), 0.01); np.add.at(big, (Ttr[:, :-1].ravel(), Ttr[:, 1:].ravel()), 1); big /= big.sum(1, keepdims=True)

    T, P, M = make_walks([Gte[i] for i in sel], a.test_walks, 7); M = np.array(sel)[M]; N = len(T)
    with torch.no_grad():
        lp = torch.log_softmax(net(with_start(torch.as_tensor(T[:, :-1], device=dv), K)).float(), -1).cpu().numpy()   # (N, L, K): position t predicts T[:, t]

    # oracle: knows the walls. Next place uniform over the open neighbours (or over all cells at the start), then one of its J renders
    def oracle_dist(g, p_prev):
        nxt = range(len(g.cells)) if p_prev is None else g.nb[p_prev]
        q = np.zeros(K)
        for n in nxt:
            np.add.at(q, g.codes[n], 1.0 / (len(nxt) * J))
        return q

    rows = []
    for i in range(N):
        g = Gte[M[i]]; walk_counts = np.zeros((K, K))
        for t in range(L):
            y = T[i, t]; q = oracle_dist(g, None if t == 0 else P[i, t - 1])
            if t == 0:
                b, ic = uni, uni
            else:
                b = big[T[i, t - 1]]; c = walk_counts[T[i, t - 1]]; ic = (c + b) / (c.sum() + 1)
            p_m = np.exp(lp[i, t])
            rows.append(dict(t=t, new=bool(t > 0 and P[i, t] not in P[i, :t]),
                             gen=-lp[i, t, y], oracle=-math.log(max(q[y], 1e-12)), unigram=-math.log(uni[y]), bigram=-math.log(b[y]), in_walk=-math.log(ic[y]),
                             gen_top1=int(p_m.argmax() == y), bigram_top1=int(b.argmax() == y), in_walk_top1=int(ic.argmax() == y), oracle_top1=int(q.argmax() == y),
                             gen_entropy=float(-(p_m * lp[i, t]).sum()), oracle_entropy=float(-(q[q > 0] * np.log(q[q > 0])).sum())))
            if t > 0:
                walk_counts[T[i, t - 1], y] += 1
    R = {k: np.array([r[k] for r in rows], float) for k in rows[0]}

    def mean(q, k):
        return round(float(R[k][q].mean()), 4)
    bins = [(0, 0), (1, 3), (4, 15), (16, 63)]
    check1 = {f"t {lo}-{hi}": {k: mean((R["t"] >= lo) & (R["t"] <= hi), k) for k in ("gen", "oracle", "in_walk", "bigram", "unigram", "gen_top1", "in_walk_top1", "bigram_top1", "oracle_top1")} for lo, hi in bins}
    check1["all t >= 1"] = {k: mean(R["t"] >= 1, k) for k in check1["t 1-3"]}
    excess = R["gen"] - R["oracle"]
    check2_curve = {int(t): round(float(excess[R["t"] == t].mean()), 4) for t in range(L)}

    # disagreement of N sampled continuations of length H, generator against an oracle walker on the true maze
    def sample(prompts, n, h):
        x = torch.as_tensor(prompts, device=dv).repeat_interleave(n, 0)
        with torch.no_grad():
            for _ in range(h):
                lg = net(with_start(x, K)[:, -L:]).float()[:, -1]
                x = torch.cat([x, torch.multinomial(torch.softmax(lg, -1), 1)], 1)
        return x[:, -h:].cpu().numpy().reshape(len(prompts), n, h)

    def disagree(S):
        n = S.shape[1]; d = (S[:, :, None] != S[:, None]).mean(-1)          # (B, n, n): share of the H steps where two continuations differ
        return d.sum((1, 2)) / (n * (n - 1))

    rng = np.random.default_rng(3); check2_samples = {}
    first = np.flatnonzero(np.arange(N) % a.test_walks < 5)                     # 5 walks per maze
    for t in (1, 2, 4, 8, 16, 32, 48):
        Sg = sample(T[first, :t], a.n_samples, a.horizon)
        So = np.zeros_like(Sg)
        for b, i in enumerate(first):
            g = Gte[M[i]]
            for s in range(a.n_samples):
                p = P[i, t - 1]
                for h in range(a.horizon):
                    nb = g.nb[p]; p = nb[int(rng.integers(len(nb)))]; So[b, s, h] = g.codes[p, int(rng.integers(J))]
        dg, do = disagree(Sg), disagree(So)
        nw = np.array([P[i, t] not in P[i, :t] for i in first])
        check2_samples[t] = dict(generator=round(float(dg.mean()), 4), oracle=round(float(do.mean()), 4), excess=round(float((dg - do).mean()), 4),
                                 excess_next_new=round(float((dg - do)[nw].mean()), 4) if nw.any() else None,
                                 excess_next_visited=round(float((dg - do)[~nw].mean()), 4) if (~nw).any() else None)
        print(f"  disagreement, prompt {t}: {json.dumps(check2_samples[t])}", flush=True)

    q1 = R["t"] >= 1
    check3 = {kind: dict(n=int((q1 & m).sum()), excess=mean(q1 & m, "gen") - mean(q1 & m, "oracle"), gen_entropy=mean(q1 & m, "gen_entropy"),
                         oracle_entropy=mean(q1 & m, "oracle_entropy"), gen_top1=mean(q1 & m, "gen_top1"))
              for kind, m in (("next place new", R["new"] == 1), ("next place visited", R["new"] == 0))}
    res = dict(K=K, mazes=len(sel), walks_per_maze=a.test_walks, walk_length=L,
               check1_predict=check1, check2_excess_by_prompt_length=check2_curve, check2_disagreement=check2_samples, check3_where=check3,
               note="losses in nats per code; excess = generator minus oracle (what the generator does not know about this maze)")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"check_{tag(a)}.json").write_text(json.dumps(res, indent=1))
    print("CHECK1", json.dumps(check1["all t >= 1"]), flush=True)
    print("CHECK2 excess at t=1,4,16,63:", [check2_curve[t] for t in (1, 4, 16, 63)], flush=True)
    print("CHECK3", json.dumps(check3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cells", "train", "check"])
    ap.add_argument("--K0", type=int, default=8192, help="fine k-means codes before the BMR merge (place_graph used 256 for one maze; 2048 was the best of its own curve on 7 Dec, so start finer)")
    ap.add_argument("--count-walks", type=int, default=32, help="walks per training maze whose transitions the BMR merge counts")
    ap.add_argument("--K", type=int, default=0, help="set from cells.npz (chosen by held-out likelihood)")
    ap.add_argument("--wm", default="long_f05")
    ap.add_argument("--family", default="random", choices=["random", "corridor"], help="random: the many_mazes mazes; corridor: one-wide corridors with rules")
    ap.add_argument("--renders", default="centre", choices=["centre", "play"], help="centre: ball near the cell middle; play: as a real hop leaves it")
    ap.add_argument("--view", default="raw", choices=["raw", "white32", "places"], help="what the codebook clusters: the raw latent (C8) or the place graph's 32-number whitened view")
    ap.add_argument("--walks", type=int, default=32, help="training walks per maze")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--test-walks", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=8)
    a = ap.parse_args()
    dict(cells=stage_cells, train=stage_train, check=stage_check)[a.stage](a)
