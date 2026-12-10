"""Gate G1 (protocol 3.1, run sheet T2): the expert walks from the start to each arm end.

    python tools/capped.py -- python envs/tmaze/gate_g1.py --per-arm 7 --sigma 0.2

Pass: at least 19 of 21 episodes (>= 90 %, the run sheet's 18/20 bar) arrive within 300 env steps with torso
z > 0.3 throughout. Writes docs/notes/g1_results.json and docs/notes/img/g1_paths.png.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from envs.tmaze.expert import Expert, walk_to  # noqa: E402
from envs.tmaze.tmaze_env import ARM_END_IJ, PMAP, make_tmaze_env  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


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
    colours = {"left": (220, 40, 40), "centre": (40, 160, 40), "right": (40, 80, 220)}
    for arm, xy, ok in paths:
        pts = [to_px(x, y) for x, y in xy]
        d.line(pts, fill=colours[arm] if ok else (0, 0, 0), width=2)
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-arm", type=int, default=7)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "notes", "g1_results.json"))
    a = ap.parse_args()

    env = make_tmaze_env(size=a.size)
    env.reset(seed=0, options=dict(game="tmaze", cue="red", food_arm="none"))
    t0 = time.time()
    expert = Expert(env, sigma=a.sigma, seed=0)
    print(f"expert loaded in {time.time() - t0:.1f} s", flush=True)

    rows, paths, seed = [], [], 0
    t0 = time.time()
    total_steps = 0
    for arm in ("left", "centre", "right"):
        for _ in range(a.per_arm):
            env.reset(seed=seed, options=dict(game="tmaze", cue="red", food_arm="none"))
            expert.set_seed(seed)
            xy = [env.get_xy().tolist()]
            r = walk_to(env, expert, goal_ij=ARM_END_IJ[arm], max_steps=a.max_steps,
                        on_step=lambda ob, info: xy.append(info["xy"].tolist()))
            total_steps += r["steps"]
            ok = r["arrived"] and not r["flipped"]
            rows.append(dict(seed=seed, arm=arm, passed=ok, arrived=r["arrived"], steps=r["steps"],
                             final_dist=round(r["final_dist"], 2), min_z=round(r["min_z"], 3)))
            paths.append((arm, xy, ok))
            print(f"seed {seed:2d} {arm:6s} pass={ok!s:5s} steps={r['steps']:3d} "
                  f"final_dist={r['final_dist']:.2f} min_z={r['min_z']:.2f}", flush=True)
            seed += 1
    dt = time.time() - t0
    n = len(rows)
    n_pass = sum(r["passed"] for r in rows)
    need = int(np.ceil(0.9 * n))
    summary = dict(episodes=n, passed=n_pass, needed=need, gate_pass=n_pass >= need, sigma=a.sigma,
                   max_steps=a.max_steps, size=a.size,
                   mean_steps_passed=float(np.mean([r["steps"] for r in rows if r["passed"]] or [np.nan])),
                   env_steps_per_s=round(total_steps / dt, 1), rows=rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1)
    os.makedirs(os.path.join(os.path.dirname(a.out), "img"), exist_ok=True)
    draw_paths(paths, os.path.join(os.path.dirname(a.out), "img", "g1_paths.png"))
    print(f"G1: {n_pass}/{n} passed (need {need}) -> {'PASS' if summary['gate_pass'] else 'FAIL'}; "
          f"mean steps {summary['mean_steps_passed']:.0f}; {summary['env_steps_per_s']} env steps/s", flush=True)


if __name__ == "__main__":
    main()
