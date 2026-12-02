"""Smoke test of the MuJoCo-3 PointMaze port through temporal-straightening's own registration.
python experiments/pointmaze_ts/smoke_env.py  -> results/pointmaze_ts/smoke_env.png"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TS = ROOT / "third_party" / "temporal-straightening"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(TS))
os.chdir(TS)
import gym
import numpy as np
import env  # noqa: F401  registers point_maze_medium
from PIL import Image

e = gym.make("point_maze_medium").unwrapped
init = np.array([1.0, 1.0, 0.0, 0.0])
obs, state = e.prepare(0, init)
frames = [obs["visual"]]
for _ in range(20):
    o, r, d, info = e.step(np.array([1.0, 0.3]))
    frames.append(o["visual"])
print("frame", frames[0].shape, frames[0].dtype, "mean", frames[0].mean().round(1), "state after 20 steps", info["state"].round(3))
assert frames[0].shape == (224, 224, 3) and frames[0].std() > 5, "blank frame"
assert not np.array_equal(frames[0], frames[-1]), "frame did not change"
# second env in the same process must not render black (shared GL context)
e2 = gym.make("point_maze_medium").unwrapped
o2, _ = e2.prepare(0, init)
assert np.array_equal(o2["visual"], frames[0]), "second env renders differently"
out = ROOT / "results" / "pointmaze_ts"; out.mkdir(parents=True, exist_ok=True)
Image.fromarray(np.concatenate([frames[0], frames[-1]], axis=1)).save(out / "smoke_env.png")
print("ok ->", out / "smoke_env.png")
