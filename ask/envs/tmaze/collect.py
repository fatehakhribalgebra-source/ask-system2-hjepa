# Copied from envs/tmaze/collect.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Collector for the cue-food T-maze + colour-game dataset (protocol 3.2-3.3, run sheet T4).

One worker:   python ask/envs/tmaze/collect.py --size 64 --seed-start 0 --episodes 20 --out-dir D
K workers:    python ask/envs/tmaze/collect.py --size 64 --seed-start 0 --episodes 3150 --workers 8 --out-dir D
Always start it through experiments/tmaze_split/capped.py (hard memory cap; JAX on CPU without preallocation).

Each worker writes `D/<name>.part-<first seed>-<last seed>.h5`, appending every episode as soon as it ends, and
resumes where it stopped (episodes already in its part file are skipped; a half-written episode is cut off).
`merge.py` then streams the parts into the single `D/<name>.h5` that H-JEPA's HDF5Dataset reads.

Episode = one trial, fully determined by its seed (env reset, episode plan and expert noise). 11 Dec version
(protocol 3.2):
- game: colour with probability --game-mix (default 0.5), else T-maze;
- start: H (80 %) or the stem bottom (20 %), with OGBench's reset noise;
- sigma 0.2 (80 %) or 0.5 (20 %);
- T-maze: cue red/amber 50/50 at C; baited arm A/B 50/50, independent of the cue (food shows there with p = 0.98);
  the expert visits 0-2 places among {C, H} (looking), then enters A or B (50/50, independent of cue and context)
  and stays until the outcome (eating 40 env steps, or the grey ring 20 env steps) ends the episode; at most
  400 env steps;
- colour game: random ball colours, look at 1-3 balls (walk to 2 m in front of each), then walk to one ball and
  stay there until the outcome (`outcome='random'`: correct with p = 1/3, independent of the rule), at most
  600 env steps. (Deviation from the run sheet's 400 for all episodes: in the pilot, 7 of 12 colour episodes hit
  400 before any outcome, because 3 looks + a choice take about 450 steps; 600 is the protocol's test-trial cap.);
- an episode also ends if the ant flips (torso z < 0.3); this is stored in `ep_flipped`.

Second collection (11 Dec, user: "don't leave the cue and food only in one place"), `--random-objects
--layout-mix 0.5`: every episode puts the cue, the two food spots (T-maze game) or the three balls (colour game) in
distinct random free cells, up to 1 m off the cell centre; half the episodes are in OGBench's antmaze-medium maze
(the H-JEPA paper's maze). Start in a random free cell. T-maze game: 0-2 looks among {the cue, a random cell}, then
enter food spot A or B (50/50) and stay to the outcome. Colour game: look at 1-3 balls from a neighbouring cell,
then touch one. Caps: MAX_STEPS_RANDOM. Extra keys: layout (0 tmaze, 1 medium), random_objects, obj_xy (6 x 2:
cue, spot A, spot B, ball left / centre / right; NaN when not shown).

Rows follow H-JEPA's convention: row t = (observation o_t, action a_t applied from o_t); the last row's action is NaN.
Per-step keys: pixels, action, xy, qpos, qvel, step_idx, ep_idx, plus the probe-only info keys and per-episode
values repeated per step (ep_seed, ep_sigma, ep_game, ep_flipped). Index keys: ep_offset, ep_len.
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import h5py  # noqa: E402
import hdf5plugin  # noqa: E402
import numpy as np  # noqa: E402

from ask.envs.tmaze.expert import Expert, walk_to  # noqa: E402
from ask.envs.tmaze.tmaze_env import (ARM_DIR, ARMS, COLOURS, CUES, LAYOUTS, PLACE_IJ, STEM_BOTTOM_IJ,  # noqa: E402
                                  ball_xy, ij_to_xy, make_tmaze_env)

MAX_STEPS = {"tmaze": 400, "colour": 600}   # colour: 1-3 looks + a choice need up to ~470 steps (pilot, 10 Dec)
LEG_MAX_STEPS = 200
LOOK_BACK = 2.0                      # look at a ball from this far in front of it
GAME_ID = {"tmaze": 0, "colour": 1}
# random objects: walks are longer (objects anywhere; the medium maze is bigger)
MAX_STEPS_RANDOM = {"tmaze": {"tmaze": 500, "colour": 700}, "medium": {"tmaze": 800, "colour": 1000}}
LEG_MAX_STEPS_RANDOM = {"tmaze": 250, "medium": 400}

# key -> (per-step shape, dtype); pixels added with the image size
STEP_KEYS = {
    "action": ((8,), np.float32), "xy": ((2,), np.float32), "qpos": ((15,), np.float32), "qvel": ((14,), np.float32),
    "step_idx": ((), np.int32), "ep_idx": ((), np.int32),
    "place": ((), np.int8), "eating": ((), np.uint8), "eat_phase": ((), np.float32), "wrong": ((), np.uint8),
    "no_food": ((), np.uint8), "cue_id": ((), np.int8), "context": ((), np.int8), "food_arm": ((), np.int8),
    "ball_colours": ((3,), np.int8),
    "chosen_ball": ((), np.int8), "outcome": ((), np.int8),
    "ep_seed": ((), np.int64), "ep_sigma": ((), np.float32), "ep_game": ((), np.int8), "ep_flipped": ((), np.uint8),
    "layout": ((), np.int8), "random_objects": ((), np.uint8), "obj_xy": ((6, 2), np.float32),
}


def plan_episode(seed, game_mix):
    rng = np.random.default_rng([seed, 7])
    game = "colour" if rng.random() < game_mix else "tmaze"
    sigma = 0.5 if rng.random() < 0.2 else 0.2
    init_ij = STEM_BOTTOM_IJ if rng.random() < 0.2 else PLACE_IJ["H"]
    if game == "tmaze":
        cue = CUES[rng.integers(2)]
        context = "AB"[rng.integers(2)]                      # baited arm, independent of the cue
        options = dict(game="tmaze", cue=cue, context=context)
        n_look = int(rng.integers(3))                        # 0-2 places among {C, H}
        looks = ["C", "H"] if rng.random() < 0.5 else ["H", "C"]
        looks = looks[:n_look]
        if looks and looks[0] == "H" and init_ij == PLACE_IJ["H"]:
            looks = looks[1:]                                # already at H
        legs = [ij_to_xy(PLACE_IJ[p]) for p in looks]
        legs.append(ij_to_xy(PLACE_IJ["AB"[rng.integers(2)]]))   # enter A or B, independent of cue and context
    else:
        colours = tuple(COLOURS[k] for k in rng.integers(3, size=3))
        options = dict(game="colour", ball_colours=colours, outcome="random")
        looked = [ARMS[k] for k in rng.permutation(3)[: rng.integers(1, 4)]]
        legs = [ball_xy(a) - LOOK_BACK * np.array(ARM_DIR[a]) for a in looked]
        legs.append(ball_xy(ARMS[rng.integers(3)]))
    options["init_ij"] = init_ij
    return dict(seed=seed, game=game, sigma=sigma, options=options, legs=legs, stay=True, rng=rng, layout="tmaze",
                max_steps=MAX_STEPS[game], leg_max=LEG_MAX_STEPS)


def plan_episode_random(seed, game_mix, layout_mix, maps):
    """11 Dec, second collection (user): objects in random cells every episode, T-maze and OGBench medium maze.
    Legs are symbolic and resolved after reset, when the env has placed the objects:
    'cue' / ('cell', ij) looks, ('look', arm) = a free cell next to that ball's cell, and the final
    ('spot', arm) or ('ball', arm), where the ant stays until the outcome."""
    rng = np.random.default_rng([seed, 7])
    layout = "medium" if rng.random() < layout_mix else "tmaze"
    game = "colour" if rng.random() < game_mix else "tmaze"
    sigma = 0.5 if rng.random() < 0.2 else 0.2
    free = [tuple(int(v) for v in c) for c in np.argwhere(maps[layout] == 0)]
    init_ij = free[rng.integers(len(free))]
    if game == "tmaze":
        options = dict(game="tmaze", cue=CUES[rng.integers(2)], context="AB"[rng.integers(2)])
        looks = ["cue", ("cell", free[rng.integers(len(free))])]
        if rng.random() < 0.5:
            looks.reverse()
        legs = looks[: int(rng.integers(3))] + [("spot", ("left", "right")[rng.integers(2)])]
    else:
        options = dict(game="colour", ball_colours=tuple(COLOURS[k] for k in rng.integers(3, size=3)),
                       outcome="random")
        legs = [("look", ARMS[k]) for k in rng.permutation(3)[: rng.integers(1, 4)]] + [("ball", ARMS[rng.integers(3)])]
    options.update(init_ij=init_ij, random_objects=True)
    return dict(seed=seed, game=game, sigma=sigma, options=options, legs=legs, stay=True, rng=rng, layout=layout,
                max_steps=MAX_STEPS_RANDOM[layout][game], leg_max=LEG_MAX_STEPS_RANDOM[layout])


def resolve_leg(env, leg, rng):
    if not isinstance(leg, (str, tuple)) or (isinstance(leg, tuple) and not isinstance(leg[0], str)):
        return np.asarray(leg, float)                  # fixed layout: already an xy
    kind = leg if isinstance(leg, str) else leg[0]
    if kind == "cue":
        return np.asarray(env.cue_xy, float)
    if kind == "cell":
        return np.asarray(env.ij_to_xy(leg[1]), float)
    if kind == "spot":
        return np.asarray(env.spot_xy[leg[1]], float)
    if kind == "ball":
        return np.asarray(env.ball_pos[leg[1]], float)
    if kind == "look":                                 # a free neighbouring cell: the ball is in view, not touched
        i, j = env.xy_to_ij(env.ball_pos[leg[1]])
        nb = [(i + di, j + dj) for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
              if 0 <= i + di < env.maze_map.shape[0] and 0 <= j + dj < env.maze_map.shape[1]
              and env.maze_map[i + di, j + dj] == 0]
        return np.asarray(env.ij_to_xy(nb[rng.integers(len(nb))]), float)
    raise ValueError(leg)


def run_episode(env, expert, plan):
    ob, info = env.reset(seed=plan["seed"], options=plan["options"])
    expert.set_seed(plan["seed"])
    rows = {k: [] for k in ("pixels", "info", "qpos", "qvel")}
    applied = []

    def add(ob, info):
        rows["pixels"].append(ob)
        rows["info"].append(info)
        rows["qpos"].append(env.data.qpos.copy())
        rows["qvel"].append(env.data.qvel.copy())

    def on_step(ob, info):
        applied.append(info["action"])
        add(ob, info)

    add(ob, info)
    steps, terminated, flipped, goal = 0, False, False, None
    legs = list(plan["legs"])
    max_steps = plan["max_steps"]
    while steps < max_steps and not terminated and not flipped:
        if legs:
            goal = resolve_leg(env, legs.pop(0), plan["rng"])
        else:                                          # last leg done: stay on the arm end / ball until the outcome
            ob, _, terminated, _, info = env.step(expert.act(env, goal, plan["sigma"]))
            on_step(ob, info)
            steps += 1
            flipped = env.data.qpos[2] < 0.3
            continue
        r = walk_to(env, expert, goal_xy=goal, sigma=plan["sigma"], max_steps=min(plan["leg_max"], max_steps - steps),
                    on_step=on_step)
        steps += r["steps"]
        terminated, flipped = r["terminated"], r["flipped"]
    n = len(rows["pixels"])
    action = np.full((n, 8), np.nan, np.float32)       # row t = (o_t, a_t); last action NaN (H-JEPA convention)
    if applied:
        action[: n - 1] = np.asarray(applied, np.float32)
    inf = rows["info"]
    ep = {
        "pixels": np.asarray(rows["pixels"], np.uint8),
        "action": action,
        "xy": np.asarray([i["xy"] for i in inf], np.float32),
        "qpos": np.asarray(rows["qpos"], np.float32),
        "qvel": np.asarray(rows["qvel"], np.float32),
        "step_idx": np.arange(n, dtype=np.int32),
        "place": np.asarray([i["place"] for i in inf], np.int8),
        "eating": np.asarray([i["eating"] for i in inf], np.uint8),
        "eat_phase": np.asarray([i["eat_phase"] for i in inf], np.float32),
        "wrong": np.asarray([i["wrong"] for i in inf], np.uint8),
        "no_food": np.asarray([i["no_food"] for i in inf], np.uint8),
        "cue_id": np.asarray([i["cue_id"] for i in inf], np.int8),
        "context": np.asarray([i["context"] for i in inf], np.int8),
        "food_arm": np.asarray([i["food_arm"] for i in inf], np.int8),
        "ball_colours": np.asarray([i["ball_colours"] for i in inf], np.int8),
        "chosen_ball": np.asarray([i["chosen_ball"] for i in inf], np.int8),
        "outcome": np.asarray([i["outcome"] for i in inf], np.int8),
        "ep_seed": np.full(n, plan["seed"], np.int64),
        "ep_sigma": np.full(n, plan["sigma"], np.float32),
        "ep_game": np.full(n, GAME_ID[plan["game"]], np.int8),
        "ep_flipped": np.full(n, int(flipped), np.uint8),
        "layout": np.asarray([i["layout"] for i in inf], np.int8),
        "random_objects": np.asarray([i["random_objects"] for i in inf], np.uint8),
        "obj_xy": np.asarray([i["obj_xy"] for i in inf], np.float32),
    }
    return ep, dict(steps=steps, terminated=bool(terminated), flipped=bool(flipped))


def open_part(path, size):
    """Open (or create) a part file; cut off any half-written episode; return (file, episodes done, rows done)."""
    f = h5py.File(path, "a")
    if "ep_len" not in f:
        f.create_dataset("pixels", (0, size, size, 3), np.uint8, maxshape=(None, size, size, 3),
                         chunks=(100, size, size, 3),
                         compression=hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
        for k, (shape, dt) in STEP_KEYS.items():
            f.create_dataset(k, (0,) + shape, dt, maxshape=(None,) + shape, chunks=(1000,) + shape)
        f.create_dataset("ep_offset", (0,), np.int64, maxshape=(None,))
        f.create_dataset("ep_len", (0,), np.int32, maxshape=(None,))
        f.attrs["image_size"] = size
    n_ep = f["ep_len"].shape[0]
    n_rows = int(f["ep_offset"][-1] + f["ep_len"][-1]) if n_ep else 0
    for k in ["pixels"] + list(STEP_KEYS):
        if f[k].shape[0] != n_rows:
            f[k].resize(n_rows, axis=0)
    return f, n_ep, n_rows


def append_episode(f, ep, ep_idx, n_rows):
    n = len(ep["pixels"])
    ep["ep_idx"] = np.full(n, ep_idx, np.int32)
    for k in ["pixels"] + list(STEP_KEYS):          # data first, index last: a crash leaves the index consistent
        f[k].resize(n_rows + n, axis=0)
        f[k][n_rows:] = ep[k]
    m = f["ep_len"].shape[0]
    f["ep_offset"].resize(m + 1, axis=0)
    f["ep_len"].resize(m + 1, axis=0)
    f["ep_offset"][m] = n_rows
    f["ep_len"][m] = n
    f.flush()
    return n_rows + n


def worker(a):
    path = os.path.join(a.out_dir, f"{a.name}.part-{a.seed_start:06d}-{a.seed_start + a.episodes - 1:06d}.h5")
    os.makedirs(a.out_dir, exist_ok=True)
    f, n_done, n_rows = open_part(path, a.size)
    if n_done:
        print(f"resuming {path}: {n_done} episodes already there", flush=True)
    envs = {"tmaze": make_tmaze_env(size=a.size)}
    if a.random_objects and a.layout_mix > 0:
        envs["medium"] = make_tmaze_env(size=a.size, layout="medium")
    for env in envs.values():
        env.reset(seed=0)
    expert = Expert(envs["tmaze"], sigma=0.2, seed=0)     # same ant, same observation: one expert for both mazes
    maps = {k: v.maze_map for k, v in envs.items()}
    t0, frames = time.time(), 0
    for e in range(n_done, a.episodes):
        seed = a.seed_start + e
        plan = (plan_episode_random(seed, a.game_mix, a.layout_mix, maps) if a.random_objects
                else plan_episode(seed, a.game_mix))
        ep, r = run_episode(envs[plan["layout"]], expert, plan)
        n_rows = append_episode(f, ep, e, n_rows)
        frames += len(ep["pixels"])
        if (e + 1) % a.log_every == 0 or e + 1 == a.episodes:
            dt = time.time() - t0
            print(f"[{os.path.basename(path)}] {e + 1}/{a.episodes} episodes, {frames / dt:.0f} frames/s, "
                  f"last: seed {seed} {plan['layout']} game {'colour' if ep['ep_game'][0] else 'tmaze'} "
                  f"len {len(ep['pixels'])} "
                  f"terminated {r['terminated']} flipped {r['flipped']}", flush=True)
    f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--name", default=None, help="default tmaze_cue_food_<size>")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--game-mix", type=float, default=0.5, help="fraction of colour-game episodes")
    ap.add_argument("--random-objects", action="store_true",
                    help="objects in random cells every episode (plan_episode_random); else the fixed T-maze layout")
    ap.add_argument("--layout-mix", type=float, default=0.0,
                    help="with --random-objects: fraction of episodes in the OGBench medium maze")
    ap.add_argument("--out-dir", default=os.path.join(os.environ.get("HJEPA_HOME", "."), "datasets"))
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args()
    a.name = a.name or f"tmaze_cue_food_{a.size}"
    if a.workers <= 1:
        return worker(a)
    # split the seed range into contiguous blocks, one single-threaded process each
    bounds = np.linspace(0, a.episodes, a.workers + 1).astype(int)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    procs = []
    for k in range(a.workers):
        n = int(bounds[k + 1] - bounds[k])
        if n == 0:
            continue
        cmd = [sys.executable, os.path.abspath(__file__), "--size", str(a.size), "--name", a.name,
               "--seed-start", str(a.seed_start + bounds[k]), "--episodes", str(n), "--game-mix", str(a.game_mix),
               "--out-dir", a.out_dir, "--log-every", str(a.log_every), "--layout-mix", str(a.layout_mix)]
        if a.random_objects:
            cmd.append("--random-objects")
        procs.append(subprocess.Popen(cmd, env=env))
    rc = max(p.wait() for p in procs)
    sys.exit(rc)


if __name__ == "__main__":
    main()
