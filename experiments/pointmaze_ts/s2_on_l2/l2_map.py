"""System 2's map on LEVEL 2 (slow latent of the many-maze H-JEPA), like the RGM on level 3 in AntMaze.
Counted from the train split of the original maze, on level 2's own clock (K = 4 model steps), all 4 phases.

python l2_map.py --maze original|closed|new   -> how well does S2 know where it is, with the map's own images?
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, "C:/hjepa")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WM, SLOW, K = "long_f05", "slow_K4_w0.5", 4


def world(maze):
    from experiments.pointmaze_ts.mazes import set_maze
    set_maze(maze)                                                  # before World(); one maze per process
    from experiments.pointmaze_ts import eval_s2 as ev
    W = ev.World(); ev.load_many(W, WM)
    return W, ev.SlowPlanner(SLOW, W), ev


def slow_of(slow, z):
    with torch.no_grad():
        return np.concatenate([slow.m.encode(torch.as_tensor(np.asarray(z[i:i + 4096], np.float32), device=slow.W.device)).cpu().numpy() for i in range(0, len(z), 4096)])


def map_states(ev):
    _, S, EP, dv = ev.load_map_data()                               # states of the train split; the lab latents are not used
    return np.asarray(S), EP, dv


def level1(W, S, tag):
    """level-1 latents of the map's states, as seen in the current maze (cached)"""
    f = HERE / f"z1_{tag}.npy"
    if not f.exists():
        t0, out = time.time(), []
        for i in range(0, len(S), 6000):
            out.append(W.encode_states(S[i:i + 6000])); print(f"  encoded {i + len(out[-1])}/{len(S)} {time.time() - t0:.0f}s", flush=True)
        np.save(f, np.concatenate(out))
    return np.load(f)


def fit_map(H, S, EP, dv, ladder="pg_BAC"):
    """pg_BAC: merged to few places on purpose (32), so that a few tries are enough to change a belief; pg_BA: 256, not merged. H: level-2 latents. Sequences = every 4th model step of an episode, each of the 4 phases counted."""
    from experiments.pointmaze_ts.eval_s2 import LADDER
    from system2.place_graph import PlaceGraph
    T = int((EP == EP[0]).sum()); seq = EP.astype(np.int64) * K + np.arange(len(EP)) % T % K
    pg = PlaceGraph(seed=0, **LADDER[ladder]).fit(H[~dv], seq[~dv], Z_dev=H[dv], EP_dev=seq[dv])
    pg.ex_idx = np.flatnonzero(~dv)[pg.ex_idx]
    return pg


def free(S, maze):
    from experiments.pointmaze_ts.mazes import MAZES
    w = np.array([[c == "#" for c in r] for r in MAZES[maze]]); c = np.argwhere(w) - 0.2
    return ~(np.abs(S[:, None, :2] - c[None]).max(-1) < 0.6).any(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--maze", default="original"); ap.add_argument("--seen", default="original"); a = ap.parse_args(); t0 = time.time()
    W, slow, ev = world(a.maze); S, EP, dv = map_states(ev)
    H = slow_of(slow, level1(W, S, a.seen)); pg = fit_map(H, S, EP, dv); ex = S[pg.ex_idx, :2]
    n = np.isfinite(pg.edge_cost()).sum(); hop = np.linalg.norm(ex[:, None] - ex[None], axis=-1)[np.isfinite(pg.edge_cost())]
    print(f"map: {pg.K} places, {n} connections, median hop {np.median(hop):.2f}, dwell {pg.tau_d.mean():.2f} slow steps, {time.time() - t0:.0f}s")
    ok = np.flatnonzero(free(S, a.maze) & dv); q = np.random.default_rng(0).choice(ok, 1500, replace=False)     # held-out episodes
    h = slow_of(slow, W.encode_states(S[q])); p = pg.f2p[pg.fine_of(h)]; e = np.linalg.norm(ex[p] - S[q, :2], axis=1)
    best = np.linalg.norm(ex[:, None] - S[q, :2][None], axis=-1).min(0)
    print(f"RESULT {a.maze}, places as seen in {a.seen}: own place's middle is {np.median(e):.2f} away (median), wrong by > 1: {100 * (e > 1).mean():.1f} %, nearest possible {np.median(best):.2f}")


