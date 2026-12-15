"""Collect first-person PointMaze Large episodes with randomly placed objects (12 Dec 2026), for Split and Mutual.

Each worker process owns ONE EgoMaze (one renderer per process: the Windows black-frame rule) and writes its own H5
shard, laid out like data/mouse/* so experiments/mouse/encode_dino.py and the mouse trainer's loader read it as is:
  pixels (N, S, S, 3) uint8 eye-level view, lzf      action (N, 2) float32 (forward, turn); NaN at each episode's last
  proprio (N, 6) cos/sin yaw, fwd/side speed, yaw rate, eating      xy (N, 2), yaw (N,)
  eating (N,) 0/1, eat_phase (N,) 0..1, food_eaten (N,) 1 at the step eating starts, food_dist (N,) agent to food (99
  when no food is present)
plus ground truth for checks only (never an input to the model):
  cell (N, 2) maze row/col, visible (N, 3) cue_a / cue_b / food in view and not behind a wall, obj_xy (N, 3, 2) NaN
  when absent, mode (N,) 0 drive, 1 visit;  ep_offset, ep_len, ep_present (E, 3), ep_mode (E,), ep_obj_cells (E, 3, 2)
  (-1 when absent; the food's first cell), ep_seed (E,), ep_obj_seed (E,);  attrs['config'] = json of the arguments.
Optional --top-size 64 adds pixels_top (N, 64, 64, 3).

Objects (--objects, the plan's Split world): each of cue A, cue B and food is present with probability --p-present
(default 1/2), independently per episode, at a random free cell. Presence and places come from their own seed
stream (ep_obj_seed), separate from the start pose and the behaviour. Without --objects no object is ever present.

Behaviour, one per episode:
  drive 50 % - smooth random driving: segments of 20-80 steps, either go to a random cell along the maze path
               (70 %) or Ornstein-Uhlenbeck (forward, turn) wandering (30 %), OU noise on every action; the paper's
               first-person data is this kind of driving.
  visit 50 % - scripted visits to whichever objects are present this episode. With food present: a look at the nearest
               present cue (the agent stops 0.5-0.6 m away facing it for 10-20 steps), then the food, where it stops within
               EAT_DIST and waits for the eating scene; then the food again where it grew back (a cue look first in
               30 % of rounds, a drive between rounds in 15 %). Without food: looks at the present cues with drives
               between them. With no object present, it drives as above.
A stuck agent (moved < 5 cm in 20 steps) backs up and turns for 10 steps.

python experiments/pointmaze_ego/collect.py --objects --name smoke --workers 2 --episodes 2 --steps 400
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


def steer(env, target, slow_radius=0.0):
    """(forward, turn) toward a point, along the maze's shortest cell path."""
    here, goal = env.cell_of(env.xy()), env.cell_of(target)
    path = env.path(here, goal)
    if len(path) <= 2:
        wp = target if len(path) == 1 or np.linalg.norm(target - env.xy()) < 1.2 else env.centre(path[1])
    else:                                       # look one cell further when the path runs straight
        a, b, c = path[0], path[1], path[2]
        straight = (b[0] - a[0], b[1] - a[1]) == (c[0] - b[0], c[1] - b[1])
        wp = env.centre(c) if straight else env.centre(b)
    d = wp - env.xy()
    err = (np.arctan2(d[1], d[0]) - env.yaw() + np.pi) % (2 * np.pi) - np.pi
    fwd = np.clip(np.cos(err), 0, 1) * 0.9
    if slow_radius > 0:
        fwd *= np.clip(np.linalg.norm(target - env.xy()) / slow_radius, 0.15, 1)
    return np.array([fwd, np.clip(2.0 * err, -1, 1)]), err


def face(env, p):
    d = p - env.xy()
    err = (np.arctan2(d[1], d[0]) - env.yaw() + np.pi) % (2 * np.pi) - np.pi
    return err


class Driver:
    """random driving: go-to-cell segments and OU wandering, with OU noise."""

    def __init__(self, env, rng, smooth=False):
        self.env, self.rng, self.left, self.mode = env, rng, 0, "goal"
        self.goal = env.centre(env.free[rng.integers(len(env.free))])
        self.ou, self.smooth = np.zeros(2), smooth

    def act(self):
        env, rng = self.env, self.rng
        if self.smooth:                                     # drive to a random cell, then to the next one
            if np.linalg.norm(self.goal - env.xy()) < 0.25:
                self.goal = env.centre(env.free[rng.integers(len(env.free))])
            self.ou += 0.1 * (-self.ou) + 0.1 * rng.normal(size=2)
            a, _ = steer(env, self.goal)
            return np.array([0.45 * a[0] + 0.05 * self.ou[0], 0.45 * a[1] + 0.15 * self.ou[1]])
        if self.left <= 0:
            self.mode = "goal" if rng.random() < 0.7 else "wander"
            self.left = int(rng.integers(20, 81))
            self.goal = env.centre(env.free[rng.integers(len(env.free))]) + rng.uniform(-0.3, 0.3, 2)
        self.left -= 1
        self.ou += 0.2 * (-self.ou) + 0.3 * rng.normal(size=2)
        if self.mode == "goal":
            a, _ = steer(env, self.goal)
            if np.linalg.norm(self.goal - env.xy()) < 0.3:
                self.left = 0
            return a + 0.25 * self.ou
        return np.array([0.55, 0.0]) + self.ou


def worker(k, a):
    import h5py
    from envs.pointmaze_ego.world import EAT_DIST, EgoMaze
    env = EgoMaze(maze=a.maze, size=a.size, p_present=a.p_present if a.objects else 0.0, top_size=a.top_size, walls=a.walls,
                  celebrate=not (a.no_celebrate or a.flag), flag=a.flag)
    out = Path(a.out) / f"w{k:02d}.h5"
    S, N0, E0 = a.size, a.episodes * a.steps, a.episodes
    with h5py.File(out, "w") as h:
        h.attrs["config"] = json.dumps(vars(a))
        px = h.create_dataset("pixels", (N0, S, S, 3), np.uint8, chunks=(1, S, S, 3), compression="lzf")
        if a.top_size:
            T = a.top_size
            pxt = h.create_dataset("pixels_top", (N0, T, T, 3), np.uint8, chunks=(16, T, T, 3), compression="lzf")
        shapes = dict(action=(2,), proprio=(6,), xy=(2,), yaw=(), eating=(), eat_phase=(), food_eaten=(),
                      food_dist=(), cell=(2,), visible=(3,), obj_xy=(3, 2), mode=())
        arr = {n: np.zeros((N0, *s), np.float32) for n, s in shapes.items()}
        for key, v in arr.items():                    # written after every episode: a crash keeps finished episodes
            h.create_dataset(key, (N0, *v.shape[1:]), np.float32, chunks=(min(N0, 4096), *v.shape[1:]))
        ep = dict(ep_offset=((), np.int64), ep_len=((), np.int64), ep_present=((3,), np.int8), ep_mode=((), np.int8),
                  ep_obj_cells=((3, 2), np.int16), ep_seed=((), np.int64), ep_obj_seed=((), np.int64))
        for key, (s, dt) in ep.items():
            h.create_dataset(key, (0, *s), dt, maxshape=(None, *s))
        n, t0 = 0, time.time()
        for e in range(E0):
            ss = np.random.SeedSequence([a.seed, k, e])
            s_start, s_obj, s_beh = (int(x.generate_state(1)[0]) for x in ss.spawn(3))
            rng = np.random.default_rng(s_beh)
            obs = env.reset(seed=s_start, obj_seed=s_obj)
            visit = a.objects and rng.random() < a.p_visit and env.present.any()
            drv = Driver(env, rng, a.drive == "smooth")
            queue, stage, hold, stuck, hist, rounds = [], None, 0, 0, [], 0
            cells0 = np.full((3, 2), -1, np.int16)
            for i, c in env.obj_cells.items():
                cells0[i] = c
            s0 = n
            for t in range(a.steps):
                # ---- record the frame first (state at t), then the action taken from it
                px[n] = env.render()
                if a.top_size:
                    pxt[n] = env.render("top")
                for key in ("proprio", "xy", "yaw", "eating", "eat_phase"):
                    arr[key][n] = obs[key]
                fxy = env.obj_xy(2) if env.present[2] else None
                arr["food_dist"][n] = np.linalg.norm(fxy - env.xy()) if fxy is not None else 99.0
                arr["cell"][n] = env.cell_of(env.xy())
                arr["visible"][n] = env.visible()
                arr["obj_xy"][n] = [env.obj_xy(i) if env.present[i] else (np.nan, np.nan) for i in range(3)]
                arr["mode"][n] = float(visit)
                # ---- choose the action
                hist.append(env.xy())
                if stuck > 0:
                    stuck -= 1
                    act = np.array([-0.6, drv.ou[1] * 0 + (1.0 if (e + t // 10) % 2 else -1.0)])
                elif len(hist) > 20 and np.linalg.norm(hist[-1] - hist[-20]) < 0.05 and env.eat_t < 0 and hold <= 0 \
                        and stage != "eat":
                    stuck, act, hist = 10, np.array([-0.6, 0.0]), []
                elif visit:
                    if not queue and stage is None:
                        cues = sorted((i for i in (0, 1) if env.present[i]), key=lambda i: env.bfs(env.cell_of(env.xy()), env.cell_of(env.obj_xy(i))))
                        if env.present[2]:                # a cue look (first round always, then 30 %), then the food
                            first = rounds == 0
                            queue = (cues[:1] if cues and (first or rng.random() < 0.3) else []) + [2]
                        else:                             # no food this episode: look at the cues, drive between
                            queue = cues
                            drv.left, stage = int(rng.integers(20, 60)), "drive"
                        rounds += 1
                        if env.present[2] and rng.random() < 0.15:      # sometimes drive a while between rounds
                            drv.left, stage = int(rng.integers(20, 60)), "drive"
                    if stage == "drive":
                        act = drv.act()
                        if drv.left <= 0:
                            stage = None
                    elif stage is None and queue:
                        tgt, stage, hold = int(queue.pop(0)), "go", 0
                        look_d = rng.uniform(0.5, 0.6)
                        if a.flag:                           # eat from different distances and angles, as the game's agent does
                            stop_f, off = rng.uniform(0.25, 0.39), rng.uniform(-0.45, 0.45)
                    if stage in ("go", "look", "eat"):
                        p = env.obj_xy(tgt)
                        dist = np.linalg.norm(p - env.xy())
                        if stage == "go":
                            stop = look_d if tgt < 2 else stop_f if a.flag else 0.27
                            if dist <= stop:
                                stage, hold = ("look", int(rng.integers(10, 21))) if tgt < 2 else ("eat", 0)
                                act = np.zeros(2)
                            else:
                                act, _ = steer(env, p, slow_radius=0.8 if tgt == 2 else 0.0)
                                act = (0.5 if a.drive == "smooth" else 1.0) * act + 0.05 * rng.normal(size=2)
                        if stage == "look":
                            hold -= 1
                            act = np.array([0.0, np.clip(2.0 * face(env, p), -1, 1)]) + 0.03 * rng.normal(size=2)
                            if hold <= 0:
                                stage = None
                                hist.clear()
                        elif stage == "eat":
                            act = np.array([0.0, np.clip(1.5 * (face(env, p) + (off if a.flag else 0)), -0.5, 0.5)])
                            if dist > (0.39 if a.flag else EAT_DIST * 0.9) and env.eat_t < 0:
                                act[0] = 0.25
                            hold += 1
                            if hold > 80 and env.eat_t < 0:   # never started (should not happen): move on
                                stage = None
                    elif stage is None:
                        act = drv.act()
                else:
                    act = drv.act()
                act = np.clip(act, -1, 1)
                if a.debug and t % 10 == 0:
                    print(f"  [w{k}e{e}] t{t} stage={stage} q={queue} xy={np.round(env.xy(), 2)} eat={env.eat_t} near={env.near_t} "
                          f"fd={arr['food_dist'][n]:.2f} act={np.round(act, 2)} stuck={stuck}", flush=True)
                if env.eat_t >= 0:
                    act = np.zeros(2)                    # eating: actions have no effect; record zeros
                arr["action"][n] = act if t < a.steps - 1 else np.nan
                obs, info = env.step(act)
                if info["food_eaten"]:
                    arr["food_eaten"][n + 1 if t < a.steps - 1 else n] = 1
                if info["eat_done"]:
                    hist.clear()
                    if stage == "eat":
                        stage = None
                n += 1
            for key, v in arr.items():
                h[key][s0:n] = v[s0:n]
            vals = dict(ep_offset=s0, ep_len=a.steps, ep_present=env.present.astype(np.int8), ep_mode=int(visit),
                        ep_obj_cells=cells0, ep_seed=s_start, ep_obj_seed=s_obj)
            for key, v in vals.items():
                h[key].resize((e + 1, *h[key].shape[1:]))
                h[key][e] = v
            h.attrs["n_frames"] = n
            h.flush()
            fps = n / (time.time() - t0)
            print(f"[w{k}] episode {e + 1}/{E0}  frames {n}  {fps:.0f} fps  mode {'visit' if visit else 'drive'}  "
                  f"present {env.present.astype(int)}  meals {env.meals}", flush=True)
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="smoke")
    ap.add_argument("--maze", default="large")
    ap.add_argument("--walls", default="region", choices=("region", "stripes", "paper"), help="stripes: the paper's look")
    ap.add_argument("--drive", default="noisy", choices=("noisy", "smooth"), help="smooth: along the corridor middle, gentle turns, as in the paper's video")
    ap.add_argument("--objects", action="store_true", help="cue A, cue B and food at random places")
    ap.add_argument("--p-present", type=float, default=0.5, help="chance each object is present in an episode")
    ap.add_argument("--p-visit", type=float, default=0.5, help="chance an episode is scripted visits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=2, help="per worker")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--top-size", type=int, default=0)
    ap.add_argument("--no-celebrate", action="store_true", help="eating only shrinks the food, no flashing scene")
    ap.add_argument("--flag", action="store_true", help="cheese with holes; a small flag rises out of it while it is eaten (no flashing scene)")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--out", default=None, help="default data/pointmaze_ego/<name>")
    a = ap.parse_args()
    a.out = a.out or str(ROOT / "data" / "pointmaze_ego" / a.name)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers) as pool:
        files = pool.starmap(worker, [(k, a) for k in range(a.workers)])
    print(f"wrote {len(files)} shards to {a.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
