"""View sheet for random object placement: per layout and game, 4 seeds; the ant is put 3 m in front (-y) of an
object so the camera (looking +y) sees it. Top: 64 px (what H-JEPA sees); with --big also 224 px.
    python envs/tmaze/render_random_views.py --out docs/notes/img/random_objects_views.png
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from envs.tmaze.tmaze_env import make_tmaze_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/notes/img/random_objects_views.png")
    ap.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    rows = [("tmaze", "tmaze", 0, "cue"), ("tmaze", "tmaze", 1, "food spot A"), ("tmaze", "colour", 4, "centre ball"),
            ("medium", "tmaze", 0, "cue"), ("medium", "tmaze", 1, "food spot A"), ("medium", "colour", 4, "centre ball")]
    seeds = [1, 2, 3, 4]
    fig, axes = plt.subplots(len(rows), len(seeds) + 1, figsize=(2.2 * (len(seeds) + 1), 2.3 * len(rows)))
    envs = {}
    for r, (layout, game, slot, label) in enumerate(rows):
        env = envs.setdefault(layout, make_tmaze_env(size=a.size, layout=layout))
        free = np.argwhere(env.maze_map == 0)
        for c, seed in enumerate(seeds):
            init = tuple(int(v) for v in free[np.random.default_rng(seed).integers(len(free))])
            _, info = env.reset(seed=seed, options=dict(game=game, random_objects=True, init_ij=init, context="A",
                                                        food_shown=True))
            o = info["obj_xy"][slot]
            env.data.qpos[:2] = o - np.array([0.0, 3.0])
            env.data.qvel[:] = 0
            mujoco.mj_forward(env.model, env.data)
            ax = axes[r, c]
            ax.imshow(env.get_ob())
            ax.set_title(f"{layout}/{game} s{seed}\n{label} cell {env.xy_to_ij(o)}", fontsize=7)
            ax.axis("off")
        # top-down map of where that object landed over 200 seeds
        ax = axes[r, -1]
        ax.imshow(env.maze_map, cmap="Greys", origin="lower")
        pts = []
        for seed in range(200):
            init = tuple(int(v) for v in free[np.random.default_rng(seed).integers(len(free))])
            _, info = env.reset(seed=seed, options=dict(game=game, random_objects=True, init_ij=init))
            pts.append(info["obj_xy"][slot])
        pts = np.array(pts)
        ax.scatter((pts[:, 0] + 4) / 4, (pts[:, 1] + 4) / 4, s=3, c="r")
        ax.set_title(f"{label}: 200 seeds", fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=100)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
