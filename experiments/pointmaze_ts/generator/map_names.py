"""Last GPT try (7 Dec): the GPT writes per-maze System 2 maps (place_maps.py: PlaceGraph per maze from 200 real
episodes, places written in shared names), tested like map_s2.py.

Agent: real steps in a held-out maze (long_f05, H-JEPA steering). Its place = the name of the latent it sees (nearest of
the shared names, raw latent). Its own map = its name-to-name moves counted (dwell-collapsed, as place_graph).
Hypotheses: the GPT (mapgen_names.pt) completes the agent's own map N times (prompt = its counted links). Weighed by the
real tries (Bayesian model comparison); disagreement picks the step for `certain`. Steering target for a name: the latent
the agent itself saw there, else the name's centroid. True map: the held-out maze's own place graph from its 200 real
episodes, in names. Scored: coverage, AUC, precision, recall (all / unseen names), best-map fit, weight on the best map,
Occam's razor (16 nats), and routes planned on the guessed map vs the agent's own map, checked against the true map.

python experiments/pointmaze_ts/generator/map_names.py [--regen 5 | --regen 0 --tries 40]
"""
from __future__ import annotations

import argparse
import heapq
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.pointmaze_ts.generator.map_s2 import Cached
from experiments.pointmaze_ts.generator.mapgen import bin_of, visits
from experiments.pointmaze_ts.generator.maze_generator import DATA, MID, OUT, test_mazes
from experiments.pointmaze_ts.generator.places import model

WHO = ("random", "untried", "certain")


def dijkstra(edges, s, g):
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
        for v, c in nb.get(u, []):
            if d + c < D.get(v, np.inf):
                D[v] = d + c; prev[v] = u; heapq.heappush(h, (d + c, v))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=20)
    ap.add_argument("--checks", default="0,5,10,20")
    ap.add_argument("--regen", type=int, default=5)
    ap.add_argument("--N", type=int, default=80)
    ap.add_argument("--looks", type=int, default=6)
    ap.add_argument("--opt-steps", type=int, default=30)
    ap.add_argument("--starts", type=int, default=2)
    a = ap.parse_args(); checks = [int(x) for x in a.checks.split(",")]
    import torch
    import experiments.pointmaze_ts.generator.map_s2 as M2
    M2.torch = torch                                                                        # Cached uses the module's torch
    from experiments.pointmaze_ts.many_mazes import Sim
    from experiments.pointmaze_ts.play_world import Body, Jepa
    names_all, walls_all = test_mazes("random")
    PM = {pm["name"]: pm for pm in pickle.load(open(DATA / "place_maps_test200.pkl", "rb"))}
    sel = [i for i, nm in enumerate(names_all) if nm.startswith("rand") and nm in PM]; walls = [walls_all[i] for i in sel]
    truth = []                                                                              # true map in names: {(i, j): linked?} over the maze's names
    for i in sel:
        pm = PM[names_all[i]]; nm = pm["name_of_place"]; E = {(int(nm[p]), int(nm[q])) for p, q in zip(*np.nonzero(pm["n0"])) if nm[p] != nm[q]}
        ns = sorted(set(nm.tolist())); truth.append({(x, y): ((x, y) in E or (y, x) in E) for x in ns for y in ns if x != y})
    rng = np.random.default_rng(0)
    starts = [(m, tuple(np.argwhere(~walls[m])[rng.integers((~walls[m]).sum())])) for m in range(len(walls)) for _ in range(a.starts)]
    agents = [(w, m, c) for w in WHO for m, c in starts]; n = len(agents)
    sim = Sim(); B = Body([walls[m] for _, m, _ in agents], [np.r_[np.array(c) + MID, 0.0, 0.0] for _, _, c in agents], sim)
    Jp = Jepa("long_f05"); dv = Jp.dv
    Cn = torch.as_tensor(np.load(DATA / "names.npz")["centroids"], device=dv).float(); sqn = (Cn ** 2).sum(1)
    ck = torch.load(DATA / "mapgen_names.pt", map_location=dv); K, LM = int(ck["K"]), int(ck["L"])
    net = model(K, ctx=LM).to(dv); net.load_state_dict(ck["model"]); net.eval(); MC = Cached(net); START, END = K + 4, K + 5

    def look():
        pics = B.pictures(range(n)); assert pics.std() > 5, "black frames"
        z = Jp.see(pics, B.x); v = Jp.vis(z); return z, v, (sqn[None] - 2 * v @ Cn.T).argmin(1).cpu().numpy()

    def own_map(i):
        vv = visits(path[i]); m = {}
        for p, q in zip(vv[:-1], vv[1:]):
            if p != q:
                m[(p, q)] = m.get((p, q), 0) + 1
        return m

    def write_maps(i):
        own = own_map(i); prompt = [START] + [t for (p, q), c in list(own.items())[: (LM - 2) // 3 - 1] for t in (p, q, K + bin_of(c))]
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
            d = dict(own); tk_ = [int(t) for t in row]
            for s in range(0, len(tk_) - 2, 3):
                p, q, c = tk_[s:s + 3]
                if p == END:
                    break
                if p < K and q < K and p != q and K <= c < K + 4:
                    d.setdefault((p, q), 1)
            out.append(d)
        return out

    p_link = lambda m, l: 0.9 if (l in m or (l[1], l[0]) in m) else 0.1
    Hb = lambda p: -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))
    z, v, cur = look(); path = [[int(c)] for c in cur]; mem = [{int(c): v[i].clone()} for i, c in enumerate(cur)]
    real = [[] for _ in range(n)]; res = {w: {} for w in WHO}; razor = {}; goal_rng = np.random.default_rng(11); t0 = time.time()

    def weigh(i):
        lw = np.array([sum(np.log(p_link(m, (p, q)) if ok else 1 - p_link(m, (p, q))) for p, q, ok in real[i]) for m in maps[i]])
        w = np.exp(lw - lw.max()); s_ = np.sort(lw); return w / w.sum(), float(s_[-1] - s_[-2])

    def fit(i, m):
        T_ = truth[agents[i][1]]; return float(np.mean([np.log(p_link(m, l)) if v_ else np.log(1 - p_link(m, l)) for l, v_ in T_.items()]))

    def score(t):
        for wname in WHO:
            q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == wname]; S = {"all": [], "unseen": []}; F, P = [], []
            for i in q:
                T_ = truth[agents[i][1]]; w = W[i]; seen = set(path[i])
                ll = np.array([fit(i, m) for m in maps[i]]); F.append((ll.max(), float(np.log(np.dot(w, np.exp(ll)))), float(np.median(ll)), float(w[ll.argmax()])))
                pbar = {l: float(sum(wk * p_link(m, l) for wk, m in zip(w, maps[i]))) for l in T_}
                for part in S:
                    L_ = [l for l in T_ if part == "all" or l[0] not in seen or l[1] not in seen]
                    y = np.array([T_[l] for l in L_], bool); p_ = np.array([pbar[l] for l in L_])
                    S[part].append(dict(y=y, p=p_, rec=float(((p_ >= 0.5) & y).sum() / max(y.sum(), 1)), prec=float(y[p_ >= 0.5].mean()) if (p_ >= 0.5).any() else np.nan))
                guess = {l: -np.log(p) for l, p in pbar.items() if p >= 0.5}; own = {}
                for (x_, y_) in own_map(i):
                    own[(x_, y_)] = 1.0; own[(y_, x_)] = 1.0
                ns = sorted({x_ for x_, _ in T_} - {path[i][-1]})
                for g in goal_rng.choice(ns, size=min(5, len(ns)), replace=False):
                    rg, ro = dijkstra(guess, path[i][-1], int(g)), dijkstra(own, path[i][-1], int(g))
                    real_ = lambda r: r is not None and all(T_.get((r[k], r[k + 1]), False) for k in range(len(r) - 1))
                    P.append(dict(unseen=int(g) not in seen, found=rg is not None, real=real_(rg), own_found=ro is not None, own_real=real_(ro)))
            F = np.array(F); r = dict(hypotheses=dict(best_map_fit=round(float(F[:, 0].mean()), 4), weighted_fit=round(float(F[:, 1].mean()), 4),
                                                       median_map_fit=round(float(F[:, 2].mean()), 4), weight_on_best_map=round(float(F[:, 3].mean()), 4)))
            for part, L_ in S.items():
                y = np.concatenate([s["y"] for s in L_]); p_ = np.concatenate([s["p"] for s in L_]); rk = np.argsort(np.argsort(p_)) + 1.0
                auc = float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1))
                r[part] = dict(links=int(len(y)), share_linked=round(float(y.mean()), 3), auc=round(auc, 4), precision=round(float(np.nanmean([s["prec"] for s in L_])), 4),
                               recall=round(float(np.mean([s["rec"] for s in L_])), 4))
            for part, keep in (("plan, all goals", lambda x: True), ("plan, unseen goals", lambda x: x["unseen"])):
                X = [x for x in P if keep(x)]
                if X:
                    r[part] = {k: round(float(np.mean([x[k] for x in X])), 3) for k in ("found", "real", "own_found", "own_real")} | dict(goals=len(X))
            res[wname][t] = r
            print(f"  t={t:2d} {wname:8s} " + "\n  ".join(f"{k} {json.dumps(v_)}" for k, v_ in r.items()), flush=True)

    maps = None
    for t in range(0, a.tries + 1):
        if (a.regen > 0 and t % a.regen == 0) or (a.regen <= 0 and t == 0):
            maps = [write_maps(i) for i in range(n)]; print(f"maps written at step {t} ({time.time() - t0:.0f} s)", flush=True)
        WL = [weigh(i) for i in range(n)]; W = [w for w, _ in WL]
        for i, (w, lo) in enumerate(WL):
            if i not in razor and lo >= 16:
                razor[i] = t
        if t in checks:
            score(t)
        if t == a.tries:
            break
        choice = np.empty(n, np.int64)
        for i, (wname, _m, _c) in enumerate(agents):
            here = path[i][-1]; cand = sorted({j for m in maps[i] for (x_, j) in m if x_ == here} | {x_ for m in maps[i] for (x_, j) in m if j == here} - {here})
            if not cand:
                cand = [int(x_) for x_ in rng.choice(K, 3)]
            if wname == "random":
                choice[i] = cand[rng.integers(len(cand))]
            elif wname == "untried":
                done_ = {(p, q) for p, q, _ok in real[i]}; fresh = [j for j in cand if (here, j) not in done_]
                choice[i] = fresh[rng.integers(len(fresh))] if fresh else cand[rng.integers(len(cand))]
            else:
                Pm = np.array([[p_link(m, (here, j)) for j in cand] for m in maps[i]]); pbar = W[i] @ Pm
                choice[i] = cand[int(np.argmax(Hb(pbar) - W[i] @ Hb(Pm) + rng.random(len(cand)) * 1e-9))]
        target = torch.stack([mem[i].get(int(choice[i]), Cn[choice[i]]) for i in range(n)]); memo = None
        for _ in range(a.looks):
            acts, memo = Jp.steer(z, target, memo, steps=a.opt_steps, mode="all")
            for i in range(n):
                B.step(i, acts[i])
            z, v, now = look()
        for i in range(n):
            here = path[i][-1]
            if now[i] == choice[i]:
                real[i].append((here, int(choice[i]), True))
            elif now[i] == here:
                real[i].append((here, int(choice[i]), False))
            path[i].append(int(now[i])); mem[i].setdefault(int(now[i]), v[i].clone())
    occ = {w: round(float(np.mean([i in razor for i, (ww, _m, _c) in enumerate(agents) if ww == w])), 3) for w in WHO}
    print("OCCAM committed share", json.dumps(occ), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"map_names_regen{a.regen}.json").write_text(json.dumps(dict(args=vars(a), mazes=len(walls), result=res, occam=occ), indent=1))


if __name__ == "__main__":
    main()
