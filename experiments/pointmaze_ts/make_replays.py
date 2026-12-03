"""Side-by-side replay videos from the trajectories eval_s2.py records (results/pointmaze_ts/s2/traj/*.npz).
Drawn from the saved positions: no simulator, model or GPU needed.

python experiments/pointmaze_ts/make_replays.py --runs mpc_s42_n50_b60_rec pg_BAC_s42_n50_b60_rec \
    --labels "MPC-GD" "MPC-GD + place graph" [--tasks 6 8 | --pick 4] [--out results/pointmaze_ts/s2/replays]

--pick N (default 4): N tasks the last run solves and the first does not, farthest first, plus 2 the last run fails.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parents[2]
S2 = ROOT / "results" / "pointmaze_ts" / "s2"
COL = dict(wall="#3d4451", path="#2a6fdb", ball="#123f85", goal="#2e9e5b", target="#e07b1a", route="#e07b1a")


def draw_maze(ax, maze):
    # wall boxes sit at (w + 1, h + 1) in the world; the ball's body starts at 1.2, so in qpos coordinates
    # a wall is centred on (w - 0.2, h - 0.2) with half-size 0.5 (maze_model_mj3.py)
    rows = maze.strip().split("\\")
    for w, line in enumerate(rows):
        for h, c in enumerate(line):
            if c == "#":
                ax.add_patch(Rectangle((w - 0.7, h - 0.7), 1, 1, color=COL["wall"], lw=0))
    ax.set_xlim(-0.7, len(rows) - 0.7); ax.set_ylim(-0.7, len(rows[0]) - 0.7)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--tasks", type=int, nargs="*")
    ap.add_argument("--pick", type=int, default=4)
    ap.add_argument("--fps", type=int, default=20, help="env steps per second")
    ap.add_argument("--out", default=str(S2 / "replays"))
    a = ap.parse_args()
    labels = a.labels or a.runs
    D = [dict(np.load(S2 / "traj" / f"{r}.npz")) for r in a.runs]
    for d in D[1:]:
        assert np.allclose(d["goal"], D[0]["goal"]) and np.allclose(d["pos"][:, 0], D[0]["pos"][:, 0]), "different tasks"
    first, last = D[0]["success"], D[-1]["success"]
    dist = np.linalg.norm(D[0]["pos"][:, 0] - D[0]["goal"], axis=1)
    tasks = a.tasks
    if not tasks:
        far = np.argsort(-dist)
        tasks = [int(k) for k in far if last[k] and not first[k]][:a.pick] + [int(k) for k in far if not last[k]][:2]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    maze = str(D[0]["maze"])
    for k in tasks:
        n_steps = [int(np.isfinite(d["pos"][k, :, 0]).sum()) for d in D]       # env steps + 1
        fig, axs = plt.subplots(1, len(D), figsize=(4.8 * len(D), 5.4), dpi=100, squeeze=False)
        art = []
        for ax, d, lab in zip(axs[0], D, labels):
            draw_maze(ax, maze)
            ax.add_patch(Circle(d["goal"][k], 0.5, fill=False, ec=COL["goal"], lw=1.5, ls="--"))   # success radius
            ax.plot(*d["goal"][k], marker="*", ms=15, color=COL["goal"], zorder=4)
            ax.plot(*d["pos"][k, 0], marker="s", ms=7, color=COL["ball"], mfc="none", zorder=4)
            route, = ax.plot([], [], "o-", color=COL["route"], alpha=0.45, lw=1.5, ms=3, zorder=2)
            tgt, = ax.plot([], [], "X", color=COL["target"], ms=10, zorder=5)
            path, = ax.plot([], [], "-", color=COL["path"], lw=2, zorder=3)
            ball, = ax.plot([], [], "o", color=COL["ball"], ms=10, zorder=6)
            art.append((route, tgt, path, ball, ax.set_title(lab + "\n ", fontsize=12)))   # two lines, so the layout leaves room
        fig.text(0.5, 0.02, "star: goal   square: start   X: target given to MPC-GD   orange line: planned route",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 0.92))
        tag = "_".join("ok" if d["success"][k] else "fail" for d in D)
        fn = out / f"task{k:02d}_{tag}.mp4"
        # 960x540-like even sizes keep H.264 happy
        with imageio.get_writer(fn, fps=a.fps, codec="libx264", quality=7, macro_block_size=2) as vw:
            end = max(n_steps)
            for t in list(range(end)) + [end - 1] * a.fps:                        # hold the last frame 1 s
                for d, m, lab, (route, tgt, path, ball, title) in zip(D, n_steps, labels, art):
                    i = min(t, m - 1); it = min(max(i - 1, 0) // 5, d["target"].shape[1] - 1)
                    p = d["pos"][k, :i + 1]
                    path.set_data(p[:, 0], p[:, 1]); ball.set_data(p[-1:, 0], p[-1:, 1])
                    tgt.set_data(d["target"][k, it, :1], d["target"][k, it, 1:])
                    r = d["route"][k, it]; r = r[np.isfinite(r[:, 0])]
                    route.set_data(r[:, 0], r[:, 1])
                    over = t >= m - 1
                    state = ("reached the goal" if d["success"][k] else "out of time") if over else "running"
                    title.set_text(f"{lab}\nmodel step {-(-i // 5)}: {state}")
                fig.canvas.draw()
                vw.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        fig.savefig(fn.with_suffix(".png"))
        plt.close(fig)
        print(f"task {k}: start-goal {dist[k]:.2f}, " + ", ".join(
            f"{l}={'ok@' + str(int(d['t_success'][k])) if d['success'][k] else 'fail'}" for l, d in zip(labels, D)), "->", fn, flush=True)


if __name__ == "__main__":
    main()
