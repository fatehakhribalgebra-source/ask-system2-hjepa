"""Explore an unseen maze until the VAE is sure of its map (docs/design/vae_design.html, curiosity as Friston et al. 2017).

Memory of seen places: every real latent the agent sees (long_f05, H-JEPA steering) goes into the shared 32-number view;
it joins the nearest remembered place if closer than RHO (the median distance between neighbouring places in training
mazes), else it is a new place. Memory is never overwritten.
Completion: the remembered places -> the VAE's encoder -> q(z) -> K samples -> K decoded clouds ("is there" > 0.5).
Curiosity: candidate targets = decoded points not in memory and within REACH x RHO of a remembered place. For a candidate x,
p(x) = share of the K completions with a point within RHO of x; disagreement = H(p) (largest at p = 1/2). Choose
argmax H(p) - travel cost. Stop ("sure") when every candidate's H(p) < SURE.
Steering: H-JEPA (MPC, every step scored) to the latent of x: the view is mapped back to the latent (mean + pseudo-inverse).

Who chooses: random (a random candidate), nearest (the nearest candidate), curious (as above). Same mazes, same starts.
Scored after `checks` tries against the maze's own place graph (place_maps_test200: places of 200 real episodes):
  visited   share of the true places the agent really reached (within RHO)
  map error mean distance of the unseen true places to the map (memory + mean completion), Hungarian-matched
  links     k-nearest links of the map vs the true place graph, on links touching unseen places (precision, recall)
  unsure    mean H(p) over the candidates (how unsure the model still is); stopped = share that declared "sure"

python experiments/pointmaze_ts/generator/explore_vae.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.pointmaze_ts.generator.maze_generator import DATA, MID, OUT, test_mazes
from experiments.pointmaze_ts.generator.maze_vae import build, complete, knn_links, load

WHO = ("random", "nearest", "curious")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=30)
    ap.add_argument("--checks", default="0,5,10,20,30")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--reach", type=float, default=2.0)
    ap.add_argument("--travel", type=float, default=0.05, help="cost per RHO of distance, in nats")
    ap.add_argument("--sure", type=float, default=0.2)
    ap.add_argument("--looks", type=int, default=6)
    ap.add_argument("--opt-steps", type=int, default=30)
    ap.add_argument("--starts", type=int, default=2)
    a = ap.parse_args(); checks = [int(x) for x in a.checks.split(",")]
    import torch
    from experiments.pointmaze_ts.many_mazes import Sim
    from experiments.pointmaze_ts.play_world import Body, Jepa
    names, walls_all = test_mazes("random"); TE = {m["name"]: m for m in load("test200")}
    sel = [i for i, nm in enumerate(names) if nm.startswith("rand") and nm in TE]; walls = [walls_all[i] for i in sel]; truth = [TE[names[i]] for i in sel]
    TR = load("train300")[:270]
    RHO = float(np.median(np.concatenate([np.sort(((m["pts"][:, None] - m["pts"][None]) ** 2).sum(-1), 1)[:, 1] ** 0.5 for m in TR[:50]])))
    print(f"RHO (median distance to the nearest place, training mazes) = {RHO:.3f}", flush=True)
    rng = np.random.default_rng(0)
    starts = [(m, tuple(np.argwhere(~walls[m])[rng.integers((~walls[m]).sum())])) for m in range(len(walls)) for _ in range(a.starts)]
    agents = [(w, m, c) for w in WHO for m, c in starts]; n = len(agents)
    sim = Sim(); B = Body([walls[m] for _, m, _ in agents], [np.r_[np.array(c) + MID, 0.0, 0.0] for _, _, c in agents], sim)
    Jp = Jepa("long_f05"); dv = Jp.dv
    S = np.load(DATA / "s2view.npz"); mean, proj = S["mean"], S["proj"]; pinv = np.linalg.pinv(proj)       # view -> latent
    ck = torch.load(DATA / "maze_vae.pt", map_location=dv); net = build(ck["Z"]).to(dv); net.load_state_dict(ck["model"]); net.eval()
    view = lambda v: (v - mean) @ proj.T
    Hb = lambda p: -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))

    def look():
        pics = B.pictures(range(n)); assert pics.std() > 5, "black frames"
        z = Jp.see(pics, B.x); v = Jp.vis(z); return z, v.cpu().numpy()

    mem = [np.zeros((0, 32), np.float32) for _ in range(n)]; memlat = [[] for _ in range(n)]
    def remember(i, v):
        y = view(v)
        if len(mem[i]) and np.sqrt(((mem[i] - y) ** 2).sum(1)).min() < RHO:
            return int(np.sqrt(((mem[i] - y) ** 2).sum(1)).argmin())
        mem[i] = np.vstack([mem[i], y[None]]); memlat[i].append(v); return len(mem[i]) - 1

    def candidates(i):
        C = complete(net, mem[i], dv, K=a.K); allp = np.concatenate(C) if any(len(c) for c in C) else np.zeros((0, 32))
        if not len(allp):
            return allp, np.zeros(0), C
        dm = np.sqrt(((allp[:, None] - mem[i][None]) ** 2).sum(-1)).min(1); keep = (dm > RHO) & (dm < a.reach * RHO); X = allp[keep]
        p = np.array([np.mean([len(c) > 0 and np.sqrt(((c - x) ** 2).sum(1)).min() < RHO for c in C]) for x in X]) if len(X) else np.zeros(0)
        return X, p, C

    def score(t, stopped):
        res = {}
        for w in WHO:
            q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == w]; R = {k: [] for k in ("visited", "map_err", "link_prec", "link_rec", "unsure", "places_in_memory")}
            for i in q:
                T = truth[agents[i][1]]["pts"]; L_true = truth[agents[i][1]]["links"]
                dvis = np.sqrt(((T[:, None] - mem[i][None]) ** 2).sum(-1)).min(1); seen = dvis < RHO; uns = np.flatnonzero(~seen)
                R["visited"].append(seen.mean()); R["places_in_memory"].append(len(mem[i]))
                Mc = complete(net, mem[i], dv, mean=True)[0]
                Mc = Mc[np.sqrt(((Mc[:, None] - mem[i][None]) ** 2).sum(-1)).min(1) > RHO] if len(Mc) else Mc
                Mp = np.vstack([mem[i], Mc]) if len(Mc) else mem[i]
                c = ((Mp[:, None] - T[None]) ** 2).sum(-1); r_, c_ = linear_sum_assignment(c); slot = np.full(len(T), -1); slot[c_] = r_
                miss = slot < 0; slot[miss] = c[:, miss].argmin(0)
                if len(uns):
                    R["map_err"].append(float(np.mean(np.sqrt(c[slot[uns], uns]))))
                    Lm = knn_links(Mp)[slot][:, slot]; mask = np.zeros_like(L_true); mask[uns] = True; mask[:, uns] = True; np.fill_diagonal(mask, False)
                    tp = (Lm & L_true & mask).sum(); R["link_prec"].append(tp / max((Lm & mask).sum(), 1)); R["link_rec"].append(tp / max((L_true & mask).sum(), 1))
                _X, p, _C = candidates(i); R["unsure"].append(float(Hb(p).mean()) if len(p) else 0.0)
            res[w] = {k: round(float(np.mean(v)), 4) for k, v in R.items() if v} | dict(stopped=round(float(np.mean([stopped[i] for i in q])), 3))
            print(f"  t={t:2d} {w:8s} {json.dumps(res[w])}", flush=True)
        return res

    z, v = look(); here = [remember(i, v[i]) for i in range(n)]; stopped = np.zeros(n, bool); out = {}; t0 = time.time()
    for t in range(0, a.tries + 1):
        if t in checks:
            out[t] = score(t, stopped); print(f"  ({time.time() - t0:.0f} s)", flush=True)
        if t == a.tries:
            break
        targets = np.zeros((n, 384), np.float32)
        for i, (w, _m, _c) in enumerate(agents):
            X, p, _C = candidates(i)
            if not len(X):
                targets[i] = memlat[i][here[i]]; continue
            d = np.sqrt(((X - mem[i][here[i]]) ** 2).sum(1)) / RHO
            if w == "random":
                k = int(rng.integers(len(X)))
            elif w == "nearest":
                k = int(d.argmin())
            else:
                if Hb(p).max() < a.sure:
                    stopped[i] = True                                                   # sure of the map: nothing left to learn
                k = int(np.argmax(Hb(p) - a.travel * d + rng.random(len(X)) * 1e-9))
            targets[i] = mean + X[k] @ pinv.T
        memo, T_ = None, torch.as_tensor(targets, device=dv)
        for _ in range(a.looks):
            acts, memo = Jp.steer(z, T_, memo, steps=a.opt_steps, mode="all")
            for i in range(n):
                if not stopped[i]:
                    B.step(i, acts[i])
            z, v = look()
            for i in range(n):
                here[i] = remember(i, v[i])
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "explore_vae.json").write_text(json.dumps(dict(args=vars(a), RHO=RHO, mazes=len(sel), result=out), indent=1))


if __name__ == "__main__":
    main()
