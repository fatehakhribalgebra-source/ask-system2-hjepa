"""Imagined mazes as System 2 maps (user, 7 Dec evening).

From the agent's real walk the generator (places.py, trained on long walks: --n-tries 220) writes N long imagined walks
(N = 80, T = 200 tries each). Each imagined walk becomes a System 2 map: places with counted links, open (a try i -> j
reached j) and blocked (it stayed at i) - the counts System 2 plans on, not a digit sequence. The maps are weighed by
Bayesian model comparison against what the agent really saw: w_m ~ prod over real tries P_m(outcome | i, j), with
P_m(open | i, j) = (open_m + 1/2) / (open_m + blocked_m + 1) (the evidence of each reduced model, Friston et al.
2512.21129, eq. 9 in spirit). The agent's guess of the maze is the Bayesian model average of the maps.

Who chooses the next real try:
  certain   the try the maps disagree most about: Info(i, j) = H[sum_m w_m P_m] - sum_m w_m H[P_m] (open / blocked), the
            information gain about which map is true; candidates = places any map links to from here + the GPT's 6 proposals
  random    one of those candidates
  untried   a candidate not yet tried from here
Maps are written again from the real walk every --regen steps; the weights take every new real try at once.

Scored after 0, 5, 10, 20 real steps against the true map (map_test.true_links): coverage = share of the maze's true
links the maps contain at all; AUC of the averaged map (open vs blocked) on the links it contains; precision and recall
of "open" (P >= 0.5); all links, and links touching a place the agent has not been to (the unseen part). Effective number
of maps = 1 / sum w^2.

Sampling uses a KV cache (the GPT's past is kept, not recomputed); checked against the plain forward pass at start.

python experiments/pointmaze_ts/generator/map_s2.py --view places --n-tries 220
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

from experiments.pointmaze_ts.generator.map_test import true_links
from experiments.pointmaze_ts.generator.maze_generator import DATA, MID, OUT, graphs, tag, test_mazes
from experiments.pointmaze_ts.generator.places import dist_table, model

WHO = ("random", "untried", "certain")


class Cached:
    """incremental decoding for places.model (nn.TransformerEncoder, norm_first, batch_first, gelu)"""

    def __init__(self, net):
        self.net = net; L0 = net.tr.layers[0]; self.H = L0.self_attn.num_heads; self.d = net.tok.embedding_dim; self.dh = self.d // self.H

    def start(self, B, Tmax, dv):
        self.k = [torch.zeros(B, self.H, Tmax, self.dh, device=dv) for _ in self.net.tr.layers]
        self.v = [torch.zeros(B, self.H, Tmax, self.dh, device=dv) for _ in self.net.tr.layers]; self.t = 0

    def step(self, tok):
        n = self.net; h = n.tok(tok) + n.pos.weight[self.t]
        for li, L in enumerate(n.tr.layers):
            x = L.norm1(h); qkv = x @ L.self_attn.in_proj_weight.T + L.self_attn.in_proj_bias
            q, k, v = (u.view(-1, self.H, self.dh) for u in qkv.split(self.d, -1))
            self.k[li][:, :, self.t] = k; self.v[li][:, :, self.t] = v
            att = torch.softmax(torch.einsum("bhd,bhtd->bht", q, self.k[li][:, :, :self.t + 1]) / math.sqrt(self.dh), -1)
            o = torch.einsum("bht,bhtd->bhd", att, self.v[li][:, :, :self.t + 1]).reshape(-1, self.d)
            h = h + L.self_attn.out_proj(o)
            h = h + L.linear2(torch.nn.functional.gelu(L.linear1(L.norm2(h))))
        self.t += 1
        return n.head(n.ln(h))


def main():
    global torch
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="places")
    ap.add_argument("--family", default="random", choices=["random", "corridor"])
    ap.add_argument("--renders", default="centre")
    ap.add_argument("--wm", default="long_f05")
    ap.add_argument("--n-tries", type=int, default=220, help="which generator: trained on walks of this many tries")
    ap.add_argument("--tries", type=int, default=20)
    ap.add_argument("--checks", default="0,5,10,20")
    ap.add_argument("--regen", type=int, default=5)
    ap.add_argument("--N", type=int, default=80, help="imagined mazes")
    ap.add_argument("--T", type=int, default=200, help="tries per imagined walk")
    ap.add_argument("--M", type=int, default=6)
    ap.add_argument("--looks", type=int, default=6)
    ap.add_argument("--opt-steps", type=int, default=30)
    ap.add_argument("--starts", type=int, default=2)
    ap.add_argument("--gen", default="walks", choices=["walks", "map", "s2map"],
                    help="walks: places.py writes imagined walks; map: whole maps of wall facts (superseded); s2map: whole System 2 maps (counted links, mapgen.py)")
    ap.add_argument("--chunk", type=int, default=512, help="imagined walks written at once (the cache of 512 x 442 tokens is about 1.9 GB)")
    a = ap.parse_args(); checks = [int(x) for x in a.checks.split(",")]
    last_regen = 0 if a.regen <= 0 else (a.tries // a.regen) * a.regen                     # --regen 0: written once, kept (Friston's fixed set)
    assert 2 + 2 * last_regen + 2 * a.T <= 2 * a.n_tries + 2, "imagined walk too long for the generator's context"
    from experiments.pointmaze_ts.many_mazes import Sim
    from experiments.pointmaze_ts.play_world import Body
    names, walls = test_mazes(a.family); sel = [i for i, nm in enumerate(names) if nm.startswith("rand")]
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"]); Gte = graphs(cells, "test")
    walls = [walls[i] for i in sel]; TL = [true_links(Gte[i], *dist_table(Gte[i])) for i in sel]
    rng = np.random.default_rng(0)
    starts = [(m, tuple(np.argwhere(~walls[m])[rng.integers((~walls[m]).sum())])) for m in range(len(walls)) for _ in range(a.starts)]
    agents = [(w, m, c) for w in WHO for m, c in starts]; n = len(agents)
    sim = Sim(); B = Body([walls[m] for _, m, _ in agents], [np.r_[np.array(c) + MID, 0.0, 0.0] for _, _, c in agents], sim)
    from experiments.pointmaze_ts.play_world import Jepa
    Jp = Jepa(a.wm); dv = Jp.dv
    Cf, f2c = torch.as_tensor(cells["fine_centroids"], device=dv), torch.as_tensor(cells["fine_to_code"], device=dv)
    mean, proj = torch.as_tensor(cells["mean"], device=dv), torch.as_tensor(cells["proj"], device=dv); sqC = (Cf ** 2).sum(1)
    lat = np.load(DATA / f"latents_{a.wm}{tag(a)[len(a.view):]}.npz")["train_z"]
    exemplar = torch.as_tensor(lat[np.maximum(cells["exemplar"], 0)].astype(np.float32), device=dv)
    net = model(K, ctx=2 * a.n_tries + 2).to(dv); net.load_state_dict(torch.load(DATA / f"genpl_{tag(a)}_L{a.n_tries}.pt", map_location=dv)["model"]); net.eval()
    S0 = 2 * K; C = Cached(net)
    if a.gen == "s2map":                                                                    # the GPT that writes System 2 maps (mapgen.py)
        from experiments.pointmaze_ts.generator.mapgen import bin_of, count_map, visits
        ck = torch.load(DATA / f"mapgen_s2_{tag(a)}_ep.pt", map_location=dv); LM = int(ck["L"])         # trained on real ball episodes
        mnet = model(K, ctx=LM).to(dv); mnet.load_state_dict(ck["model"]); mnet.eval(); MC = Cached(mnet); START, END = K + 4, K + 5
        EP = np.load(DATA / "episodes_places_test.npz"); ep_names = [str(x) for x in EP["names"]]; TL2 = []
        for i_m, gi in enumerate(sel):                                                      # the true map: counted the same way from the maze's 40 real episodes
            g = Gte[gi]; mi = ep_names.index(names[gi]); dense = {}
            for r in EP["codes"][EP["maze"] == mi]:
                v = visits(r)
                for p_, q_ in zip(v[:-1], v[1:]):
                    dense[(p_, q_)] = dense.get((p_, q_), 0) + 1
            _tl, pc = TL[i_m]
            cell_xy = np.array(g.cells); pairs = {}
            for i, ci in pc.items():
                for j, cj in pc.items():
                    if i != j and (np.abs(cell_xy[ci][:, None] - cell_xy[cj][None]).sum(-1) == 1).any():
                        pairs[(i, j)] = (i, j) in dense or (j, i) in dense
            TL2.append((pairs, pc))
        TL = TL2

        def write_maps(i_agent):
            """the agent's own counted links (place_graph counting of its places) as prompt -> N System 2 maps {(i, j): count}"""
            v = visits(seqs[i_agent][1::2]); own = {}
            for p, q in zip(v[:-1], v[1:]):
                own[(p, q)] = own.get((p, q), 0) + 1
            prompt = [START] + [t for (p, q), c in list(own.items())[: (LM - 2) // 3 - 1] for t in (p, q, K + bin_of(c))]
            with torch.no_grad():
                x = torch.as_tensor([prompt] * a.N, device=dv); MC.start(a.N, LM, dv)
                for s in range(len(prompt)):
                    lg = MC.step(x[:, s])
                done = torch.zeros(a.N, dtype=torch.bool, device=dv); gen = []
                for s in range(len(prompt), LM - 1):
                    k = (s - 1) % 3; lg = lg.float(); mask = torch.full_like(lg, -1e9)
                    if k == 0:
                        mask[:, :K] = 0; mask[:, END] = 0
                    elif k == 1:
                        mask[:, :K] = 0
                    else:
                        mask[:, K:K + 4] = 0
                    tk = torch.multinomial(torch.softmax(lg + mask, -1), 1)[:, 0]; tk = torch.where(done, torch.full_like(tk, END), tk)
                    done |= tk == END; gen.append(tk)
                    if done.all():
                        break
                    lg = MC.step(tk)
            rows = torch.stack(gen, 1).cpu().numpy() if gen else np.zeros((a.N, 0), np.int64); out = []
            for row in rows:
                d = dict(own); toks = [int(t) for t in row]
                for s in range(0, len(toks) - 2, 3):
                    p, q, c = toks[s:s + 3]
                    if p == END:
                        break
                    if p < K and q < K and K <= c < K + 4:
                        d.setdefault((p, q), 1)
                out.append(d)
            return out

    if a.gen == "map":                                                                      # the GPT that writes whole maps (mapgen.py)
        ck = torch.load(DATA / f"mapgen_{tag(a)}.pt", map_location=dv); LM = int(ck["L"])
        mnet = model(K, ctx=LM).to(dv); mnet.load_state_dict(ck["model"]); mnet.eval(); MC = Cached(mnet)
        OPEN, BLOCK, START, END = K, K + 1, K + 2, K + 3

        def write_maps(facts):
            """real facts [(i, j, open?)] -> N maps {(i, j): [open, blocked]} written by mapgen, the facts as prompt"""
            f = list(dict.fromkeys(facts))[: (LM - 2) // 3 - 1]
            prompt = [START] + [t for i, j, ok in f for t in (i, j, OPEN if ok else BLOCK)]
            with torch.no_grad():
                x = torch.as_tensor([prompt] * a.N, device=dv); MC.start(a.N, LM, dv)
                for s in range(len(prompt)):
                    lg = MC.step(x[:, s])
                done = torch.zeros(a.N, dtype=torch.bool, device=dv); gen = []
                for s in range(len(prompt), LM - 1):
                    k = (s - 1) % 3; lg = lg.float(); mask = torch.full_like(lg, -1e9)
                    if k == 0:
                        mask[:, :K] = 0; mask[:, END] = 0
                    elif k == 1:
                        mask[:, :K] = 0
                    else:
                        mask[:, OPEN] = 0; mask[:, BLOCK] = 0
                    tk = torch.multinomial(torch.softmax(lg + mask, -1), 1)[:, 0]; tk = torch.where(done, torch.full_like(tk, END), tk)
                    done |= tk == END; gen.append(tk)
                    if done.all():
                        break
                    lg = MC.step(tk)
            G_ = torch.stack(gen, 1).cpu().numpy() if gen else np.zeros((a.N, 0), np.int64); out = []
            for row in G_:
                d = {(i, j): ([4, 0] if ok else [0, 4]) for i, j, ok in f}
                toks = [int(t) for t in row]
                for s in range(0, len(toks) - 2, 3):                                          # the written facts, until END
                    i, j, o = toks[s:s + 3]
                    if i == END:
                        break
                    if i < K and j < K and o in (OPEN, BLOCK):
                        d.setdefault((i, j), [4, 0] if o == OPEN else [0, 4])
                out.append(d)
            return out

    with torch.no_grad():                                                                   # the cache gives the same answer as the plain pass
        xt = torch.randint(0, K, (4, 9), device=dv); xt[:, 1::2] += K; xt[:, 0] = S0
        C.start(4, 16, dv); last = [C.step(xt[:, s]) for s in range(xt.shape[1])][-1]
        err = (torch.softmax(last, -1) - torch.softmax(net(xt).float()[:, -1], -1)).abs().max().item()
        print(f"cache check: largest probability difference {err:.2e}", flush=True); assert err < 2e-3          # rounding of the fused kernels

    def imagine(prompts):
        """prompts: list of equal-length token lists -> (len, N, 2T) imagined continuations"""
        P = torch.as_tensor(np.array(prompts), device=dv).repeat_interleave(a.N, 0); out = []
        with torch.no_grad():
            for c0 in range(0, len(P), a.chunk):
                x = P[c0:c0 + a.chunk]; C.start(len(x), x.shape[1] + 2 * a.T, dv)
                for s in range(x.shape[1]):
                    lg = C.step(x[:, s])
                gen = []
                for s in range(2 * a.T):
                    lg = lg.float(); part = lg[:, K:] if s % 2 == 0 else lg[:, :K]
                    tk = torch.multinomial(torch.softmax(part, -1), 1)[:, 0] + (K if s % 2 == 0 else 0); gen.append(tk); lg = C.step(tk)
                out.append(torch.stack(gen, 1).cpu().numpy())
        return np.concatenate(out).reshape(len(prompts), a.N, 2 * a.T)

    def maps_of(start_place, conts):
        """N imagined walks -> per map: {(i, j): [open, blocked]}"""
        M = []
        for row in conts:
            d, prev = {}, start_place
            for s in range(0, len(row), 2):
                j, o = int(row[s]) - K, int(row[s + 1]); c = d.setdefault((prev, j), [0, 0])
                if o == j:
                    c[0] += 1
                elif o == prev:
                    c[1] += 1
                prev = o
            M.append(d)
        return M

    def p_open(m, l):
        if a.gen == "s2map":                                                                # a System 2 map: a link that was counted is a route, one never counted is not
            return 0.9 if (l in m or (l[1], l[0]) in m) else 0.1
        c = m.get(l)
        return 0.5 if c is None else (c[0] + 0.5) / (c[0] + c[1] + 1.0)

    Hb = lambda p: -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))

    def look():
        pics = B.pictures(range(n)); assert pics.std() > 5, "black frames"
        z = Jp.see(pics, B.x); v = Jp.vis(z); y = (v - mean) @ proj.T
        return z, v, f2c[(sqC[None] - 2 * y @ Cf.T).argmin(1)].cpu().numpy()

    z, v, cur = look(); seqs = [[S0, int(c)] for c in cur]; mem = [{int(c): v[i].clone()} for i, c in enumerate(cur)]
    real = [[] for _ in range(n)]                                                           # real tries: (i, j, opened?)
    maps = None; logw = None; res = {w: {} for w in WHO}; t0 = time.time()

    def weigh(i):
        lw = np.array([sum(np.log(p_open(m, (ii, jj)) if ok else 1 - p_open(m, (ii, jj))) for ii, jj, ok in real[i]) for m in maps[i]])
        w = np.exp(lw - lw.max()); s = np.sort(lw)
        return w / w.sum(), float(s[-1] - s[-2]) if len(s) > 1 else 0.0                     # weights, Occam's log odds (best vs next)

    def truth_ll(i, m):
        """how well one map fits the TRUE maze: mean log P_m(true outcome) over the maze's links (scoring only)"""
        tl, _pc = TL[agents[i][1]]
        return float(np.mean([np.log(p_open(m, l)) if v else np.log(1 - p_open(m, l)) for l, v in tl.items()]))
    razor = {i: None for i in range(n)}                                                     # first step with log odds >= 16, and whether that map is the best one

    import heapq
    goal_rng = np.random.default_rng(11)

    def dijkstra(edges, s, g):
        """edges {(i, j): cost} -> route [s, ..., g] or None"""
        nb = {}
        for (i, j), c in edges.items():
            nb.setdefault(i, []).append((j, c))
        D, prev, h = {s: 0.0}, {}, [(0.0, s)]
        while h:
            d, u = heapq.heappop(h)
            if u == g:
                r = [g]
                while r[-1] != s:
                    r.append(prev[r[-1]])
                return r[::-1]
            if d > D.get(u, np.inf):
                continue
            for v_, c in nb.get(u, []):
                if d + c < D.get(v_, np.inf):
                    D[v_] = d + c; prev[v_] = u; heapq.heappush(h, (d + c, v_))
        return None

    def plan_check(i):
        """System 2 plans on the guessed map (Bayesian average of the maps) and on the agent's own counted map; is each route real?"""
        tl, pc = TL[agents[i][1]]; w = W[i]; visited = set(seqs[i][1::2]); here = int(seqs[i][-1])
        places = sorted(pc); goals = [int(x) for x in goal_rng.choice(places, size=min(5, len(places)), replace=False) if x != here]
        cand = set().union(*[set(m) for m in maps[i]]) | {(j, k) for (k, j) in set().union(*[set(m) for m in maps[i]])}
        guess = {}
        for l in cand:
            p = sum(wk * p_open(m, l) for wk, m in zip(w, maps[i]))
            if p >= 0.5:
                guess[l] = -np.log(p)
        v = [int(c) for k, c in enumerate(seqs[i][1::2]) if k == 0 or c != seqs[i][1::2][k - 1]]
        own = {}
        for p_, q_ in zip(v[:-1], v[1:]):
            own[(p_, q_)] = 1.0; own[(q_, p_)] = 1.0
        real = lambda r: all(tl.get((r[k], r[k + 1]), tl.get((r[k + 1], r[k]), False)) for k in range(len(r) - 1))
        out = []
        for g in goals:
            rg, ro = dijkstra(guess, here, g), dijkstra(own, here, g)
            out.append(dict(unseen=g not in visited, found=rg is not None, real=bool(rg is not None and real(rg)),
                            own_found=ro is not None, own_real=bool(ro is not None and real(ro))))
        return out

    def score(t):
        for wname in WHO:
            q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == wname]; S = {"all": [], "unseen": []}
            for i in q:
                tl, _pc = TL[agents[i][1]]; w = W[i]; visited = set(seqs[i][1::2])
                known = set().union(*[set(m) for m in maps[i]])
                for part in S:
                    links = [l for l in tl if part == "all" or l[0] not in visited or l[1] not in visited]
                    have = [l for l in links if l in known]
                    pbar = np.array([sum(wk * p_open(m, l) for wk, m in zip(w, maps[i])) for l in have])
                    y = np.array([tl[l] for l in have], bool)
                    S[part].append(dict(cov=len(have) / max(len(links), 1), y=y, p=pbar,
                                        rec=float(((pbar >= 0.5) & y).sum() / max(sum(tl[l] for l in links), 1)),
                                        prec=float(y[pbar >= 0.5].mean()) if (pbar >= 0.5).any() else np.nan, neff=1 / float((w ** 2).sum())))
            fit = []
            for i in q:                                                                     # does the weighing find the best hypothesis?
                ll = np.array([truth_ll(i, m) for m in maps[i]]); w = W[i]
                fit.append((ll.max(), float(np.log(sum(wk * np.exp(ll_) for wk, ll_ in zip(w, ll)))), float(w[ll.argmax()]), int(w.argmax() == ll.argmax()), float(np.median(ll))))
            fit = np.array(fit)
            r = dict(hypotheses=dict(best_map_fit=round(float(fit[:, 0].mean()), 4), weighted_fit=round(float(fit[:, 1].mean()), 4),
                                     median_map_fit=round(float(fit[:, 4].mean()), 4), weight_on_best_map=round(float(fit[:, 2].mean()), 4),
                                     top_weight_is_best_map=round(float(fit[:, 3].mean()), 3),
                                     committed_by_razor=round(float(np.mean([razor[i] is not None for i in q])), 3)))
            P_ = [x for i in q for x in plan_check(i)]
            for part, keep in (("plan, all goals", lambda x: True), ("plan, unseen goals", lambda x: x["unseen"])):
                X = [x for x in P_ if keep(x)]
                if X:
                    r[part] = dict(goals=len(X), route_found=round(float(np.mean([x["found"] for x in X])), 3), route_real=round(float(np.mean([x["real"] for x in X])), 3),
                                   own_map_route_found=round(float(np.mean([x["own_found"] for x in X])), 3), own_map_route_real=round(float(np.mean([x["own_real"] for x in X])), 3))
            for part, L in S.items():
                y = np.concatenate([s["y"] for s in L]); p = np.concatenate([s["p"] for s in L])
                rk = np.argsort(np.argsort(p)) + 1.0; auc = float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1))
                r[part] = dict(coverage=round(float(np.mean([s["cov"] for s in L])), 4), auc=round(auc, 4), share_open=round(float(y.mean()), 3),
                               precision=round(float(np.nanmean([s["prec"] for s in L])), 4), recall=round(float(np.mean([s["rec"] for s in L])), 4),
                               maps_effective=round(float(np.mean([s["neff"] for s in L])), 2))
            res[wname][t] = r
            print(f"  t={t:2d} {wname:8s} hypotheses {json.dumps(r['hypotheses'])}\n  {'':13s} all {json.dumps(r['all'])}\n  {'':13s} unseen {json.dumps(r['unseen'])}"
                  + "".join(f"\n  {'':13s} {k} {json.dumps(r[k])}" for k in ("plan, all goals", "plan, unseen goals") if k in r), flush=True)

    for t in range(0, a.tries + 1):
        if (a.regen > 0 and t % a.regen == 0) or (a.regen <= 0 and t == 0):              # write the maps (again) from the real walk
            if a.gen == "s2map":
                maps = [write_maps(i) for i in range(n)]
            elif a.gen == "map":
                maps = [write_maps(real[i]) for i in range(n)]
            else:
                conts = imagine(seqs); maps = [maps_of(seqs[i][-1], conts[i]) for i in range(n)]
            razor = {i: None for i in range(n)}
            print(f"maps written at step {t} ({time.time() - t0:.0f} s)", flush=True)
        WL = [weigh(i) for i in range(n)]; W = [w for w, _ in WL]
        for i, (w, lo) in enumerate(WL):                                                    # Occam's razor: 16 nats (Friston et al.)
            if razor[i] is None and lo >= 16:
                ll = [truth_ll(i, m) for m in maps[i]]; razor[i] = (t, int(np.argmax(w) == int(np.argmax(ll))))
        if t in checks:
            score(t)
        if t == a.tries:
            break
        lg = net(torch.as_tensor(np.array(seqs), device=dv)).float()[:, -1]
        pt = torch.softmax(lg[:, K:], -1); pt[torch.arange(n), torch.as_tensor(cur, device=dv)] = 0
        prop = torch.topk(pt, a.M, -1).indices.cpu().numpy()
        choice = np.empty(n, np.int64)
        for i, (wname, _m, _c) in enumerate(agents):
            cand = sorted({int(j) for j in prop[i]} | {j for m in maps[i] for (ii, j) in m if ii == cur[i] and j != cur[i]})
            if wname == "random":
                choice[i] = cand[rng.integers(len(cand))]
            elif wname == "untried":
                done = {(ii, jj) for ii, jj, _ok in real[i]}; fresh = [j for j in cand if (int(cur[i]), j) not in done]
                choice[i] = fresh[rng.integers(len(fresh))] if fresh else cand[rng.integers(len(cand))]
            else:
                P = np.array([[p_open(m, (int(cur[i]), j)) for j in cand] for m in maps[i]]); pbar = W[i] @ P
                info = Hb(pbar) - W[i] @ Hb(P); choice[i] = cand[int(np.argmax(info + rng.random(len(cand)) * 1e-9))]
        target = torch.stack([mem[i].get(int(choice[i]), exemplar[choice[i]]) for i in range(n)]); memo = None
        for _ in range(a.looks):
            acts, memo = Jp.steer(z, target, memo, steps=a.opt_steps, mode="all")
            for i in range(n):
                B.step(i, acts[i])
            z, v, code = look()
        for i in range(n):
            if code[i] == choice[i]:
                real[i].append((int(cur[i]), int(choice[i]), True))
            elif code[i] == cur[i]:
                real[i].append((int(cur[i]), int(choice[i]), False))
            seqs[i] += [K + int(choice[i]), int(code[i])]; mem[i].setdefault(int(code[i]), v[i].clone())
        cur = code
    OUT.mkdir(parents=True, exist_ok=True)
    rz = {w: [razor[i] for i, (ww, _m, _c) in enumerate(agents) if ww == w] for w in WHO}
    rz = {w: dict(committed=round(float(np.mean([x is not None for x in v])), 3), mean_step=round(float(np.mean([x[0] for x in v if x])), 2) if any(v) else None,
                  committed_to_best_map=round(float(np.mean([x[1] for x in v if x])), 3) if any(v) else None) for w, v in rz.items()}
    print("OCCAM", json.dumps(rz), flush=True)
    (OUT / f"map_s2_{tag(a)}_regen{a.regen}{'' if a.gen == 'walks' else '_' + a.gen}.json").write_text(json.dumps(dict(args=vars(a), mazes=len(walls), result=res, occam=rz), indent=1))


if __name__ == "__main__":
    main()
