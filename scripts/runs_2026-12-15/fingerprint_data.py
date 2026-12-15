"""Which collect.py settings made yesterday's training data? Physics only (no rendering): replay the collector's driving and
compare the action mean / std per model step with the buffers stored in yesterday's checkpoints."""
import argparse, sys, time
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT))
import numpy as np, torch
import mujoco
import envs.pointmaze_ego.world as W
from experiments.pointmaze_ego.collect import Driver


class NoRender:
    def __init__(self, *a, **k): pass


mujoco.Renderer = NoRender


def drive(seed, k, style, steps, walls="paper"):
    """the drive branch of collect.worker, episode 0"""
    env = W.EgoMaze(maze="medium", walls=walls, p_present=0.0)
    ss = np.random.SeedSequence([seed, k, 0])
    s_start, s_obj, s_beh = (int(x.generate_state(1)[0]) for x in ss.spawn(3))
    rng = np.random.default_rng(s_beh)
    env.reset(seed=s_start, obj_seed=s_obj)
    drv, hist, stuck, out = Driver(env, rng, style == "smooth"), [], 0, np.zeros((steps, 2), np.float32)
    for t in range(steps):
        hist.append(env.xy())
        if stuck > 0:
            stuck -= 1
            act = np.array([-0.6, 1.0 if (t // 10) % 2 else -1.0])
        elif len(hist) > 20 and np.linalg.norm(hist[-1] - hist[-20]) < 0.05:
            stuck, act, hist = 10, np.array([-0.6, 0.0]), []
        else:
            act = drv.act()
        act = np.clip(act, -1, 1)
        out[t] = act if t < steps - 1 else 0
        env.step(act)
    return out


def stats(*runs):
    x = torch.from_numpy(np.concatenate(runs).reshape(-1, 10))
    return x.mean(0).numpy(), x.std(0).numpy()


def ref(name):
    m = torch.load(ROOT / f"checkpoints/pointmaze_split/{name}_fp16.pt", map_location="cpu", weights_only=False)["model"]
    return m["pred.a_mean"].float().numpy(), m["pred.a_std"].float().numpy()


np.set_printoptions(precision=5, suppress=True, linewidth=200)
r1, rm = ref("theirs_dino_lam1"), ref("theirs_dino_mix_lam1")
print("stored smooth mean", r1[0], "std", r1[1]); print("stored mix    mean", rm[0], "std", rm[1])
t0 = time.time()
smooth = drive(0, 0, "smooth", 100000)
s = stats(smooth)
print(f"smooth seed 0: mean diff {np.abs(s[0] - r1[0]).max():.5f} std diff {np.abs(s[1] - r1[1]).max():.5f}  ({time.time() - t0:.0f} s)", flush=True)
want = 2 * rm[0] - r1[0]
print("implied mean of the second half of mix:", want)
for style in ("noisy", "smooth"):
    for seed in (0, 1, 2, 3, 5, 7, 10, 42, 100, 777):
        for k in (0, 1):
            if style == "smooth" and seed == 0 and k == 0:
                continue
            b = stats(smooth, drive(seed, k, style, 100000))
            d = np.abs(b[0] - rm[0]).max(), np.abs(b[1] - rm[1]).max()
            print(f"mix + {style} seed {seed} w{k}: mean diff {d[0]:.5f} std diff {d[1]:.5f}", flush=True)
            if max(d) < 5e-4:
                print("MATCH"); sys.exit()
