# Copied from experiments/mouse/collect.py @ mouse-env-2026-12-09 3566c2a (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Collect transitions in the mouse world for training the DINOv2 JEPA (9 Dec 2026).

Each worker process owns ONE MouseWorld (one renderer per process: the Windows black-frame rule) and writes its own
H5 shard, laid out like the H-JEPA AntMaze files so the same kind of loader works:
  pixels (N, S, S, 3) uint8 ego view, lzf      action (N, 2) float32 (forward, turn); NaN at each episode's last step
  proprio (N, 6)  cos/sin yaw, fwd/side speed, yaw rate, head nod      xy (N, 2), yaw (N,)
  eating (N,) 0/1, eat_phase (N,) 0..1, food_eaten (N,) 1 at the step eating starts, food_dist (N,) nose to nearest food
  ep_offset (E,), ep_len (E,);  attrs['config'] = json of the arguments
Optional --top-size 64 adds pixels_top (N, 64, 64, 3): the top camera, like the ant frames.

Behaviour (exploration with plenty of eating): segments of 20-80 steps, each one of
  food 45%  - go to the nearest food along the maze path       goal 35% - go to a random cell
  wander 20% - smooth random (Ornstein-Uhlenbeck) actions
plus OU noise on every action, and a random burst when stuck. Eaten food reappears at a random cell.

python experiments/mouse/collect.py --name smoke --workers 2 --episodes 2 --steps 400
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np


def nav_action(env, target_xy):
    lay = env.lay
    path = lay.path(lay.cell_of(env.mouse_xy()), lay.cell_of(target_xy))
    wp = target_xy if len(path) <= 2 else lay.centre(*path[1])
    d = wp - env.mouse_xy()
    err = (np.arctan2(d[1], d[0]) - env.mouse_yaw() + np.pi) % (2 * np.pi) - np.pi
    return np.array([np.clip(np.cos(err), 0, 1) * 0.9, np.clip(2.0 * err, -1, 1)])


def worker(k, a):
    import h5py
    from ask.envs.mouse.world import MouseWorld
    rng = np.random.default_rng(a.seed * 1000 + k)
    env = MouseWorld(layout=a.layout, seed=a.layout_seed, size=a.size, views=(), n_food=a.n_food)
    out = Path(a.out) / f"w{k:02d}.h5"
    S, N0 = a.size, a.episodes * a.steps
    cells = env.free_cells()
    with h5py.File(out, "w") as h:
        h.attrs["config"] = json.dumps(vars(a))
        ds = dict(pixels=h.create_dataset("pixels", (N0, S, S, 3), np.uint8, chunks=(1, S, S, 3), compression="lzf"))
        if a.top_size:
            T = a.top_size
            ds["pixels_top"] = h.create_dataset("pixels_top", (N0, T, T, 3), np.uint8, chunks=(16, T, T, 3), compression="lzf")
        arr = {n: np.zeros((N0, *shp), np.float32) for n, shp in
               dict(action=(2,), proprio=(6,), xy=(2,), yaw=(), eating=(), eat_phase=(), food_eaten=(), food_dist=()).items()}
        for key, v in arr.items():              # written after every episode: a crash keeps all finished episodes
            h.create_dataset(key, (N0, *v.shape[1:]), np.float32, chunks=(min(N0, 4096), *v.shape[1:]))
        for key in ("ep_offset", "ep_len"):
            h.create_dataset(key, (0,), np.int64, maxshape=(None,))
        offs, lens, n, t0 = [], [], 0, time.time()
        for e in range(a.episodes):
            obs = env.reset(seed=int(rng.integers(1 << 30)))
            offs.append(n)
            s0 = n
            mode, left, ou, goal, hist = "food", 0, np.zeros(2), None, []
            for t in range(a.steps):
                # ---- record the frame first (state at t), then the action taken from it
                ds["pixels"][n] = env.render("ego")
                if a.top_size:
                    ds["pixels_top"][n] = env.render("top", size=a.top_size)
                act_f = [i for i in range(env.n_food) if env.food_active[i]]
                fxy = [env.data.mocap_pos[env.food_mocap[i]][:2] for i in act_f]
                nose = env.nose_xy()
                for key, v in (("proprio", obs["proprio"]), ("xy", obs["xy"]), ("yaw", obs["yaw"]),
                               ("eating", obs["eating"]), ("eat_phase", obs["eat_phase"])):
                    arr[key][n] = v
                arr["food_dist"][n] = min((np.linalg.norm(f - nose) for f in fxy), default=99.0)
                # ---- choose the action
                if left <= 0:
                    mode = rng.choice(["food", "goal", "wander"], p=[0.45, 0.35, 0.2])
                    left = int(rng.integers(20, 81))
                    goal = env.lay.centre(*cells[rng.integers(len(cells))]) + rng.uniform(-0.3, 0.3, 2)
                hist.append(env.mouse_xy())
                if len(hist) > 30 and np.linalg.norm(hist[-1] - hist[-30]) < 0.05 and mode != "wander":
                    mode, left = "wander", 20
                ou += 0.25 * (-ou) + 0.35 * rng.normal(size=2)
                if mode == "food" and fxy:
                    tgt = min(fxy, key=lambda f: len(env.lay.path(env.lay.cell_of(env.mouse_xy()), env.lay.cell_of(f))))
                    act = nav_action(env, tgt) + 0.25 * ou
                elif mode in ("goal", "food"):
                    act = nav_action(env, goal) + 0.25 * ou
                else:
                    act = np.array([0.5, 0.0]) + ou
                act = np.clip(act, -1, 1)
                if env.eat_t >= 0:
                    act = np.zeros(2)            # eating: actions have no effect; record zeros
                arr["action"][n] = act if t < a.steps - 1 else np.nan
                left -= 1
                obs, info = env.step(act)
                if info["food_eaten"]:
                    arr["food_eaten"][n + 1 if t < a.steps - 1 else n] = 1
                if "eat_done" in info:           # food grows back somewhere else, away from the mouse
                    while True:
                        c = cells[rng.integers(len(cells))]
                        if np.linalg.norm(env.lay.centre(*c) - env.mouse_xy()) > 2.0:
                            break
                    env.place_food(info["eat_done"], env.lay.centre(*c) + rng.uniform(-0.25, 0.25, 2))
                n += 1
            lens.append(a.steps)
            for key, v in arr.items():
                h[key][s0:n] = v[s0:n]
            for key, v in (("ep_offset", offs), ("ep_len", lens)):
                h[key].resize((len(v),))
                h[key][-1] = v[-1]
            h.attrs["n_frames"] = n
            h.flush()
            fps = n / (time.time() - t0)
            print(f"[w{k}] episode {e + 1}/{a.episodes}  frames {n}  {fps:.0f} fps  "
                  f"eating {arr['eating'][:n].mean():.1%}  meals {int(arr['food_eaten'][:n].sum())}", flush=True)
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="smoke")
    ap.add_argument("--layout", default="maze")
    ap.add_argument("--layout-seed", type=int, default=0, help="the maze (one fixed maze, like AntMaze medium)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=2, help="per worker")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--top-size", type=int, default=0)
    ap.add_argument("--n-food", type=int, default=6)
    a = ap.parse_args()
    a.out = str(ROOT / "data" / "mouse" / a.name)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        files = pool.starmap(worker, [(k, a) for k in range(a.workers)])
    mb = sum(Path(f).stat().st_size for f in files) / 2**20
    nf = a.workers * a.episodes * a.steps
    print(f"done: {nf} frames in {time.time() - t0:.0f} s, {mb:.0f} MB ({mb * 1024 / nf:.0f} KB/frame) -> {a.out}")


if __name__ == "__main__":
    main()
