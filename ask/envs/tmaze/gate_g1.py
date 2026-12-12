# Copied from envs/tmaze/gate_g1.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Gate G1 (run sheet 11 Dec, T2): the expert walks to every place.

    python experiments/tmaze_split/capped.py -- python ask/envs/tmaze/gate_g1.py

24 walks at sigma = 0.2: H->C, H->A, H->B, C->A, C->B, C->H, 4 each (the start is the place's cell centre with
OGBench's reset noise). Pass: at least 22 of 24 arrive (torso within 1.0 m of the place centre) within 300 env steps
with torso z > 0.3 throughout. Writes docs/notes/g1_results.json and docs/notes/img/g1_paths.png.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import numpy as np  # noqa: E402
import psutil  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from ask.envs.tmaze.expert import Expert, walk_to_place  # noqa: E402
from ask.envs.tmaze.tmaze_env import PLACE_IJ, PMAP, make_tmaze_env  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
ROUTES = [("H", "C"), ("H", "A"), ("H", "B"), ("C", "A"), ("C", "B"), ("C", "H")]
COLOURS = {"C": (40, 160, 40), "A": (220, 40, 40), "B": (40, 80, 220), "H": (200, 140, 0)}


def draw_paths(paths, path):
    s = 24                                   # px per metre
    H, W = len(PMAP), len(PMAP[0])
    img = Image.new("RGB", (W * 4 * s, H * 4 * s), "white")
    d = ImageDraw.Draw(img)
    to_px = lambda x, y: ((x + 6) * s, (H * 4 - (y + 6)) * s)       # cell (i,j) spans x in [4j-6, 4j-2]
    for i in range(H):
        for j in range(W):
            if PMAP[i][j]:
                x0, y0 = to_px(4 * j - 6, 4 * i - 2)
                d.rectangle([x0, y0, x0 + 4 * s, y0 + 4 * s], fill=(60, 60, 60))
    for dst, xy, ok in paths:
        d.line([to_px(x, y) for x, y in xy], fill=COLOURS[dst] if ok else (0, 0, 0), width=2)
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-route", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "notes", "g1_results.json"))
    a = ap.parse_args()

    proc = psutil.Process()
    env = make_tmaze_env(size=a.size)
    env.reset(seed=0, options=dict(game="tmaze", cue="red", context="A", food_shown=False))
    expert = Expert(env, sigma=a.sigma, seed=0)

    rows, paths, seed, total_steps, peak = [], [], 0, 0, 0
    t0 = time.time()
    for src, dst in ROUTES:
        for _ in range(a.per_route):
            # food hidden, so entering A/B gives the ring; the walk stops on arrival anyway (before the 10 entry steps)
            env.reset(seed=seed, options=dict(game="tmaze", cue="red", context="A", food_shown=False,
                                              init_ij=PLACE_IJ[src]))
            expert.set_seed(seed)
            xy = [env.get_xy().tolist()]
            r = walk_to_place(env, expert, dst, max_steps=a.max_steps,
                              on_step=lambda ob, info: xy.append(info["xy"].tolist()))
            total_steps += r["steps"]
            ok = r["arrived"] and not r["flipped"]
            rows.append(dict(seed=seed, src=src, dst=dst, passed=ok, arrived=r["arrived"], reached=r["place"],
                             steps=r["steps"], final_dist=round(r["final_dist"], 2), min_z=round(r["min_z"], 3)))
            paths.append((dst, xy, ok))
            peak = max(peak, proc.memory_info().rss)
            print(f"seed {seed:2d} {src}->{dst} pass={ok!s:5s} steps={r['steps']:3d} reached={r['place']} "
                  f"final_dist={r['final_dist']:.2f} min_z={r['min_z']:.2f}", flush=True)
            seed += 1
    dt = time.time() - t0
    n, n_pass = len(rows), sum(r["passed"] for r in rows)
    need = 22 * n // 24
    summary = dict(episodes=n, passed=n_pass, needed=need, gate_pass=n_pass >= need, sigma=a.sigma,
                   max_steps=a.max_steps, size=a.size, peak_rss_gb=round(peak / 2**30, 2),
                   mean_steps_passed=float(np.mean([r["steps"] for r in rows if r["passed"]] or [np.nan])),
                   per_route={f"{s}->{d}": sum(r["passed"] for r in rows if (r["src"], r["dst"]) == (s, d))
                              for s, d in ROUTES},
                   env_steps_per_s=round(total_steps / dt, 1), rows=rows)
    os.makedirs(os.path.join(os.path.dirname(a.out), "img"), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1)
    draw_paths(paths, os.path.join(os.path.dirname(a.out), "img", "g1_paths.png"))
    print(f"G1: {n_pass}/{n} passed (need {need}) -> {'PASS' if summary['gate_pass'] else 'FAIL'}; "
          f"per route {summary['per_route']}; mean steps {summary['mean_steps_passed']:.0f}; "
          f"{summary['env_steps_per_s']} env steps/s; peak RSS {summary['peak_rss_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
