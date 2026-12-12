# Copied from experiments/pointmaze_ts/many_mazes.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Many-maze PointMaze data, generated with our own simulator (3 Dec 2026). No lab data is read or needed.

Why: the released world model has memorised its one maze (maze_shift.py). Here every training maze has a different 6 x 6
interior, so a model can only predict collisions by reading the walls from the image.

python experiments/pointmaze_ts/many_mazes.py --check                         # same pixels / physics as MazeEnv?
python experiments/pointmaze_ts/many_mazes.py --mazes 2000 --eps 5 --split train [--seed 0]
python experiments/pointmaze_ts/many_mazes.py --test --split test               # the held-out mazes
-> data/many_mazes/<split>.npz

Held out from training: closed, shortcut, new (mazes.py) and 40 random mazes (HELD_SEED). 'original' is in training.
Episodes as the lab's: 100 env steps, a frame every 5 (20 frames), start in a free cell +-0.25 with velocity U(-5.2, 5.2).
Actions: half the episodes U(-1, 1) per step, as the lab; half held pushes of 5-25 steps plus noise (what MPC-GD plans
look like, and far more wall contacts).

Storage: one background per maze + a CROP x CROP patch around the ball per frame (exact, checked), about 5 KB a frame.
One MjModel for all mazes: all 36 inner blocks exist, absent ones are put in a hidden geom group with collisions off
(one GL context per process; the camera and stat.extent are the original maze's).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np

from experiments.pointmaze_ts.mazes import MAZES, ORIGINAL

CROP, FS, T_ENV, HELD_SEED = 40, 5, 100, 987654
OUT = ROOT / "data" / "many_mazes"


def simulator():
    """The MuJoCo-3 port; their env package must be imported first (it imports the port itself)."""
    sys.path.insert(0, str(ROOT / "third_party" / "temporal-straightening"))
    import env.pointmaze  # noqa: F401
    from ask.envs.pointmaze_ts import maze_model_mj3
    return maze_model_mj3


key = lambda g: np.asarray(g, bool).tobytes()
grid_of = lambda rows: np.array([[c == "#" for c in r] for r in rows])


def connected(w):
    free = ~w
    seen = np.zeros_like(free); st = [tuple(np.argwhere(free)[0])]; seen[st[0]] = True
    while st:
        x, y = st.pop()
        for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if free[a, b] and not seen[a, b]:
                seen[a, b] = True; st.append((a, b))
    return seen.sum() == free.sum()


def random_maze(rng):
    """Add inner walls at random, keeping the free space connected, until 8-16 of the 36 inner cells are walls."""
    w = np.ones((8, 8), bool); w[1:7, 1:7] = False
    n = rng.integers(8, 17)
    for c in rng.permutation(36):
        if w[1:7, 1:7].sum() >= n:
            break
        x, y = divmod(int(c), 6)
        w[x + 1, y + 1] = True
        if not connected(w):
            w[x + 1, y + 1] = False
    return w


def held_out():
    rng = np.random.default_rng(HELD_SEED)
    h = {n: grid_of(MAZES[n]) for n in ("closed", "shortcut", "new")}
    return h | {f"rand{i:02d}": random_maze(rng) for i in range(40)}


class Sim:
    def __init__(self, render=True):
        mm = simulator()
        self.mm = mm
        self.m = mujoco.MjModel.from_xml_string(mm._xml("\\".join(["########"] * 8)))
        o = mm._shared_model(mm.ORIGINAL_MEDIUM)
        self.m.stat.extent = o.stat.extent; self.m.stat.center[:] = o.stat.center
        self.d = mujoco.MjData(self.m)
        self.gid = np.array([[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"wall_{x}_{y}") for y in range(8)] for x in range(8)])
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "particle_site")
        self.target = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "target_site")
        self.con = (int(self.m.geom_contype[self.gid[0, 0]]), int(self.m.geom_conaffinity[self.gid[0, 0]]))
        od = mujoco.MjData(o); od.qpos[:] = mm.RENDER_INIT_STATE[:2]; mujoco.mj_forward(o, od)
        self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE; self.cam.fixedcamid = -1
        self.cam.lookat[:] = np.median(od.geom_xpos, axis=0)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = o.stat.extent, 90.0, -90.0
        self.r = mujoco.Renderer(self.m, height=224, width=224) if render else None

    def set_maze(self, w):
        for g, on in zip(self.gid.ravel(), np.asarray(w).ravel()):
            self.m.geom_contype[g], self.m.geom_conaffinity[g] = self.con if on else (0, 0)
            self.m.geom_group[g] = 0 if on else 5                      # groups 3-5 are not drawn

    def rollout(self, state, acts):
        """states after each env step, including the start: (T + 1, 4). Same order of calls as MazeEnv.step."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = state[:2], state[2:]
        mujoco.mj_forward(m, d)
        out = np.empty((len(acts) + 1, 4)); out[0] = state
        for t, a in enumerate(acts):
            d.qvel[:] = np.clip(d.qvel, -5.0, 5.0)
            mujoco.mj_forward(m, d)
            d.ctrl[:] = np.clip(a, -1.0, 1.0)
            mujoco.mj_step(m, d, 5)
            out[t + 1, :2], out[t + 1, 2:] = d.qpos, d.qvel
        return out

    def image(self, xy, ball=True):
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:] = xy, 0
        m.site_group[self.site] = 0 if ball else 5
        mujoco.mj_forward(m, d)
        d.site_xpos[self.target] = [11.0, 11.0, 0.0]                   # MazeEnv.set_marker without a target
        self.r.update_scene(d, camera=self.cam)
        img = self.r.render()
        return np.ascontiguousarray(img[::-1]) if self.mm.FLIP_VERTICAL else img.copy()


def sample_start(w, rng):
    c = np.argwhere(~w); c = c[rng.integers(len(c))]
    return np.r_[c + rng.uniform(-0.25, 0.25, 2), rng.uniform(-5.2, 5.2, 2)]


def sample_actions(rng, held, n=T_ENV):
    if not held:
        return rng.uniform(-1, 1, (n, 2))
    a = np.empty((0, 2))
    while len(a) < n:
        a = np.r_[a, np.repeat(rng.uniform(-1.2, 1.2, (1, 2)), rng.integers(5, 26), 0)]
    return np.clip(a[:n] + rng.normal(0, 0.2, (n, 2)), -1, 1)


def patch(img, bg):
    """top-left corner and CROP x CROP patch that turns bg into img."""
    ys, xs = np.nonzero((img != bg).any(-1))
    if len(ys) == 0:
        raise RuntimeError("the ball is not visible")
    y, x = min(int(ys.min()), 224 - CROP), min(int(xs.min()), 224 - CROP)
    if ys.max() >= y + CROP or xs.max() >= x + CROP:
        raise RuntimeError(f"ball patch larger than {CROP}: {ys.min(), ys.max(), xs.min(), xs.max()}")
    return (y, x), img[y:y + CROP, x:x + CROP]


def generate(sim, mazes, eps, rng, extra=None):
    nT = T_ENV // FS
    N = len(mazes) * eps
    D = dict(walls=np.array(mazes), bg=np.empty((len(mazes), 224, 224, 3), np.uint8), maze=np.repeat(np.arange(len(mazes)), eps),
             states=np.empty((N, nT, 4), np.float32), actions=np.empty((N, nT, FS * 2), np.float32),
             corner=np.empty((N, nT, 2), np.int16), crop=np.empty((N, nT, CROP, CROP, 3), np.uint8))
    cf = {k: np.full((N, nT, 2), np.nan, np.float32) for k in (extra or {})}     # same start and actions, other walls
    t0 = time.time()
    for i, w in enumerate(mazes):
        runs = []
        for e in range(eps):
            s, a = sample_start(w, rng), sample_actions(rng, held=e % 2 == 1)
            runs.append((s, a))
        for k, cw in (extra or {}).items():
            sim.set_maze(cw)
            for e, (s, a) in enumerate(runs):
                if not cw[tuple(np.round(s[:2]).astype(int))]:
                    cf[k][i * eps + e] = sim.rollout(s, a)[:-1:FS, :2]
        sim.set_maze(w)
        D["bg"][i] = sim.image([1.0, 1.0], ball=False)
        for e, (s, a) in enumerate(runs):
            j = i * eps + e
            S = sim.rollout(s, a)[:-1:FS]
            D["states"][j], D["actions"][j] = S, a.reshape(nT, FS * 2)
            for t in range(nT):
                D["corner"][j, t], D["crop"][j, t] = patch(sim.image(S[t, :2]), D["bg"][i])
        if (i + 1) % 100 == 0 or i + 1 == len(mazes):
            print(f"  mazes {i + 1}/{len(mazes)}  {(i + 1) * eps * nT / (time.time() - t0):.0f} frames/s", flush=True)
    return D | {f"cf_{k}": v for k, v in cf.items()}


def check():
    """Pixels and physics against MazeEnv compiled for the same maze (original; MazeEnv keeps one GL context of its own)."""
    mm = simulator()
    rng = np.random.default_rng(0)
    sim = Sim(render=False)
    for name, rows in MAZES.items():                                    # physics, every named maze
        w = grid_of(rows); env = mm.MazeEnv(maze_spec="\\".join(rows)); sim.set_maze(w); worst = 0
        for k in range(20):
            s, a = sample_start(w, rng), sample_actions(rng, k % 2 == 1)
            env.sim.reset(); env.set_state(s[:2], s[2:]); ref = [s]
            for u in a:
                env.step(u); ref.append(np.r_[env.data.qpos, env.data.qvel])
            worst = max(worst, np.abs(sim.rollout(s, a) - np.array(ref)).max())
        print(f"physics {name}: largest state difference over 20 episodes {worst:.2e}")
    env = mm.MazeEnv(maze_spec=mm.ORIGINAL_MEDIUM); env.prepare_for_render()
    pts = [sample_start(grid_of(ORIGINAL), rng)[:2] for _ in range(20)]
    ref = []
    for p in pts:
        env.set_state(p, np.zeros(2)); env.set_marker(); ref.append(env._render_frame())
    sim = Sim(); sim.set_maze(grid_of(ORIGINAL))
    new = [sim.image(p) for p in pts]
    diff = np.abs(np.array(ref, int) - np.array(new, int))
    print(f"pixels original: max difference {diff.max()}, share of pixels that differ {(diff.max(-1) > 0).mean():.5f}")
    bg = sim.image([1.0, 1.0], ball=False)
    size = [patch(im, bg) for im in new]
    ok = all((lambda b: (b.__setitem__((slice(y, y + CROP), slice(x, x + CROP)), c), np.array_equal(b, im))[1])(bg.copy())
             for im, ((y, x), c) in zip(new, size))
    print("background + patch rebuilds the image exactly:", ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--test", action="store_true", help="the held-out mazes + the original, 40 episodes each")
    ap.add_argument("--mazes", type=int, default=2000)
    ap.add_argument("--eps", type=int, default=5)
    ap.add_argument("--test-eps", type=int, default=40, help="episodes per held-out maze with --test (7 Dec: 200 for per-maze place graphs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    if a.check:
        check(); sys.exit()
    rng = np.random.default_rng(a.seed + (10 ** 6 if a.test else 0))
    H = held_out()
    if a.test:
        names = ["original", *H]; mazes = [grid_of(ORIGINAL), *H.values()]; eps = a.test_eps
        extra = dict(original=grid_of(ORIGINAL), open=np.pad(np.zeros((6, 6), bool), 1, constant_values=True))
    else:
        bad = {key(w) for w in H.values()}; mazes, names, eps, extra = [grid_of(ORIGINAL)], ["original"], a.eps, None
        seen = {key(mazes[0])}
        while len(mazes) < a.mazes:
            w = random_maze(rng)
            if key(w) not in bad and key(w) not in seen:
                seen.add(key(w)); mazes.append(w); names.append("")
    t0 = time.time()
    D = generate(Sim(), mazes, eps, rng, extra)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{a.split}.npz", names=np.array(names), **D)
    print(f"saved {a.split}: {len(mazes)} mazes, {len(D['maze'])} episodes, {D['states'].shape[0] * D['states'].shape[1]} frames, "
          f"{(OUT / f'{a.split}.npz').stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f} s", flush=True)
