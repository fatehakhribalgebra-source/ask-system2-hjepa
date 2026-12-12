# Copied from experiments/pointmaze_ts/explore_cells.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Stage 4a: how well does System 2 CHOOSE where to explore? (4 Dec 2026)

40 random mazes never trained on, 3 starts each, one life of --plays x 300 env steps without a reset. Real simulator; a simple controller moves the ball to the
middle of the next cell and the agent is told its cell. Dreams = the many-maze JEPA's (dream_sides.py), used only at cells really reached.
Every env step: share of the free cells visited, share of the 36 inner cells right in its map (more probable answer), bits still unknown to it (-log2 P(truth)).
'random pushes' = no System 2: random pushes held 5-25 steps, as the training data; its map = cells visited + what is usual.
python experiments/pointmaze_ts/explore_cells.py [--plays 1 --jobs 8] -> results/pointmaze_ts/explore/cells.json, .npz
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

O = ROOT / "results" / "pointmaze_ts" / "explore"
WHO = {"random pushes": None, "random cells": dict(who="random"), "nearest not visited": dict(who="frontier"), "nearest + dreams": dict(who="frontier", sides=1), "curious + dreams": dict(who="curious", sides=1),
       "dreamt routes, no JEPA dreams": dict(who="routes"), "dreamt routes + dreams, one number per cell": dict(who="routes", sides=1, joint=False), "dreamt routes + dreams": dict(who="routes", sides=1), "knows the maze": dict(who="oracle")}
MID, KP, KD = -0.2, 2.5, 0.6


def life(job):
    import mujoco
    from experiments.pointmaze_ts.many_mazes import Sim, sample_actions
    from ask.system2.explorer import INNER, Explorer
    name, i, k, steps = job; D = np.load(O / "sides.npz"); w, base = D["unseen_walls"][i], float(D["base"]); cfg = WHO[name]; rng = np.random.default_rng(1000 * i + k); cells = np.argwhere(~w); c0 = cells[rng.integers(len(cells))]
    global SIM
    if "SIM" not in globals():
        SIM = Sim(render=False)
    S = SIM; S.set_maze(w); m, d = S.m, S.d; mujoco.mj_resetData(m, d); d.qpos[:] = c0 + MID; mujoco.mj_forward(m, d); truth = np.array([not w[j // 8, j % 8] for j in INNER]); n_free = int(truth.sum())
    cov, right, bits, stop = np.zeros(steps), np.zeros(steps), np.zeros(steps), -1; seen, tries = {tuple(c0)}, [0, 0]; cell = lambda: tuple(np.round(d.qpos - MID).astype(int))

    def env(a):
        d.qvel[:] = np.clip(d.qvel, -5, 5); mujoco.mj_forward(m, d); d.ctrl[:] = np.clip(a, -1, 1); mujoco.mj_step(m, d, 5); seen.add(cell())

    def mark(t, p):
        cov[t] = sum(not w[c] for c in seen) / n_free; right[t] = ((p > 0.5) == truth).mean(); bits[t] = -np.log2(np.where(truth, p, 1 - p).clip(1e-4)).sum()
    if cfg is None:
        A = np.concatenate([sample_actions(rng, held=True) for _ in range(steps // 100 + 1)])
        for t in range(steps):
            env(A[t]); mark(t, np.array([0.999 if (j // 8, j % 8) in seen else base for j in INNER]))
        return name, i, k, cov, right, bits, stop, tries, 0.0
    cfg = dict(cfg); cfg["sides"] = D["unseen"][i] if cfg.get("sides") else None; X = Explorer(start=int(8 * c0[0] + c0[1]), prior=D["wall_counts"], base=base, seed=1000 * i + k, true=w, **cfg); t, think = 0, 0.0
    while t < steps:
        q = time.perf_counter(); g = X.act(); think += time.perf_counter() - q; p = X.B.p[INNER].copy()
        if g is None:                                                   # nothing left to learn: it stops
            stop = t
            for u in range(t, steps):
                mark(u, p)
            break
        goal = np.array([g // 8, g % 8]) + MID; tries[0] += 1; ok = False
        for s in range(25):
            env(KP * (goal - d.qpos) - KD * d.qvel); mark(t, p); t += 1; e = np.abs(goal - d.qpos).max()
            if e < 0.25:
                ok = True; break
            if t >= steps or (s >= 7 and e > 0.5 and np.abs(d.qvel).max() < 0.3):
                break
        q = time.perf_counter()
        if ok:
            X.arrive(g)
        elif t < steps:
            tries[1] += 1; X.blocked(g)
        think += time.perf_counter() - q
    return name, i, k, cov, right, bits, stop, tries, think


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--plays", type=int, default=1); ap.add_argument("--starts", type=int, default=3); ap.add_argument("--mazes", type=int, default=40); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--tag", default=""); a = ap.parse_args(); T = 300 * a.plays; t0 = time.time()
    J = [(n, i, k, T) for n in WHO for i in range(a.mazes) for k in range(a.starts)]; R = {n: [] for n in WHO}
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(life, J, chunksize=4):
            R[r[0]].append(r[1:])
            if len(R[r[0]]) == a.mazes * a.starts:
                C = np.array([x[2] for x in R[r[0]]]); print(f"{r[0]:46s} covered after 50/100/150/200/300 steps: {[round(float(C[:, t - 1].mean()), 3) for t in (50, 100, 150, 200, 300)]}  {time.time() - t0:.0f}s", flush=True)
    res, keep = {}, {}
    for n, L in R.items():
        C, G, H = (np.array([x[j] for x in L]) for j in (2, 3, 4)); g = lambda x: x.reshape(a.mazes, a.starts, -1).mean(1); se = lambda x: round(float(x.std(0, ddof=1) / np.sqrt(len(x))), 3); full = np.array([np.argmax(c >= 0.9) + 1 if (c >= 0.9).any() else np.nan for c in C]); st = np.array([x[5] for x in L])
        res[n] = dict({f"covered_{t}": [round(float(C[:, t - 1].mean()), 3), se(g(C)[:, t - 1])] for t in (50, 100, 150, 200, 300, 600) if t <= T}, steps_to_90=dict(reached=round(float(np.isfinite(full).mean()), 3), median=(lambda v: None if v > 1e8 else float(v))(np.sort(np.where(np.isfinite(full), full, 1e9))[len(full) // 2])), **{f"map_right_{t}": round(float(G[:, t - 1].mean()), 3) for t in (100, 200, 300, 600) if t <= T},
                      **{f"bits_unknown_{t}": round(float(H[:, t - 1].mean()), 2) for t in (100, 200, 300, 600) if t <= T}, stopped=round(float((st >= 0).mean()), 3), blocked_moves=round(float(np.sum([x[6][1] for x in L]) / max(1, np.sum([x[6][0] for x in L]))), 3), think_ms_per_move=round(1000 * float(np.sum([x[7] for x in L]) / max(1, np.sum([x[6][0] for x in L]))), 1))
        keep[n] = C.astype(np.float32); keep[n + "|map"] = G.astype(np.float32); print("RESULT", n, json.dumps(res[n]), flush=True)
    (O / f"cells{a.tag}.json").write_text(json.dumps(dict(args=vars(a), wall_s=round(time.time() - t0), results=res), indent=1)); np.savez_compressed(O / f"cells{a.tag}.npz", **keep)


if __name__ == "__main__":
    main()
