"""Compare our MuJoCo-3 PointMaze renders with the lab's mujoco-py renders (examples/*.mp4 shipped with the
medium states). For each example video, find the dataset episode whose replay matches it best, then report the
pixel error of our render, with and without the vertical flip.
python -I experiments/pointmaze_ts/check_render.py  -> results/pointmaze_ts/check_render.{json,png}"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TS = ROOT / "third_party" / "temporal-straightening"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(TS))
os.chdir(TS)
import gym
import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image

import env  # noqa: F401
import system2.ts_compat.maze_model_mj3 as mj3

DATA = ROOT / "data" / "ts_data" / "point_maze_medium_states"
OUT = ROOT / "results" / "pointmaze_ts"; OUT.mkdir(parents=True, exist_ok=True)

meta = torch.load(DATA / "metadata.pth", weights_only=False)
print("metadata:", meta if not isinstance(meta, dict) else {k: (v if np.ndim(v) == 0 else np.shape(v)) for k, v in meta.items()})
states = torch.load(DATA / "states.pth").float().numpy()
print("states", states.shape)

e = gym.make("point_maze_medium").unwrapped


def render_state(s, flip):
    mj3.FLIP_VERTICAL = flip
    e._cam_lookat = None
    e.prepare(0, s[:4])
    return e._render_frame().astype(np.float32)


res = {}
panels = []
for vid in sorted((DATA / "examples").glob("*.mp4"))[:4]:
    frames = iio.imread(vid)  # (T, H, W, 3)
    f0 = frames[0].astype(np.float32)
    if f0.shape[:2] != (224, 224):
        f0 = np.asarray(Image.fromarray(frames[0]).resize((224, 224), Image.BILINEAR), dtype=np.float32)
    # find the episode whose first state renders closest (agent position is the only thing that moves)
    best = None
    for flip in (True, False):
        for i in range(0, 50):  # example videos are named act0..act9: look among the first episodes
            r = render_state(states[i, 0], flip)
            err = float(np.abs(r - f0).mean())
            if best is None or err < best[0]:
                best = (err, i, flip)
        # floor: same maze, agent elsewhere -> how much of the error is the agent alone
    err, ep, flip = best
    other = float(np.abs(render_state(states[ep, 0], not flip) - f0).mean())
    res[vid.name] = {"video_shape": list(frames.shape), "best_episode": ep, "best_flip": flip,
                     "mean_abs_err": round(err, 2), "err_other_flip": round(other, 2)}
    print(vid.name, res[vid.name], flush=True)
    panels.append(np.concatenate([f0, render_state(states[ep, 0], flip)], axis=1).astype(np.uint8))

(OUT / "check_render.json").write_text(json.dumps(res, indent=1))
Image.fromarray(np.concatenate(panels, axis=0)).save(OUT / "check_render.png")
print("->", OUT / "check_render.png")
