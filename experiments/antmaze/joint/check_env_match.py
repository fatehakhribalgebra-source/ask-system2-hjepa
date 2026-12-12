# Copied from experiments/antmaze/joint/check_env_match.py @ antmaze-resnet-2026-12-09 2356bdb (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Does the live AntMaze env give our model the same inputs as the training H5? (9 Dec 2026, after 0/50 planning)

Set the env to (qpos, qvel) of val-H5 frames, render, and compare pixels and proprio with the H5 rows; then encode
both with the trained model and compare latents. Also prints what the env's info['proprio'] holds.
python experiments/antmaze/joint/check_env_match.py --tag j_svreg_s0
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "H-JEPA")); sys.path.insert(0, str(ROOT / "experiments" / "antmaze" / "joint"))
import gymnasium as gym
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import stable_worldmodel  # noqa: F401  (registers swm/ ask.envs)
import torch

from train_ant_joint import OUT, VAL_H5, Joint, proprio27, stats

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="j_svreg_s0"); a = ap.parse_args()
ck = torch.load(OUT / "runs" / a.tag / "ckpt.pt", map_location="cpu", weights_only=False); g = ck["args"]
m = Joint(g["mode"], g["D"], g["P"], g["encoder"], g["lam"], g["beta"]); m.load_state_dict(ck["model"]); m.eval()
st = stats()
env = gym.make("swm/OGBAntMaze-v0", ob_type="pixels", width=64, height=64, camera_name="back", maze_type="medium",
               dataset_type="stitch")
env.reset(seed=0); u = env.unwrapped
print("h5 keys / env info proprio:", end=" ")
with h5py.File(VAL_H5, "r") as h:
    print(list(h.keys()))
    off, ln = h["ep_offset"][:], h["ep_len"][:]
    rows = []
    for e in (0, 5, 17, 40):
        for t in (0, 30):
            i = int(off[e] + t)
            qp, qv, px = h["qpos"][i], h["qvel"][i], h["pixels"][i]
            u.set_state(qp, qv)
            img = u.render() if hasattr(u, "render") else None
            _, _, _, _, info = env.step(np.zeros(8)) if img is None else (None, None, None, None, {})
            rows.append((px, img, qp, qv))
    _, info = env.reset(seed=1)
    print("env info proprio shape", np.shape(info.get("proprio")), "qpos", np.shape(info.get("qpos")))
d = []
for px, img, qp, qv in rows:
    img = np.asarray(img)
    d.append(np.abs(px.astype(float) - img.astype(float)).mean())
print("pixel |h5 - env| mean per frame (0-255):", np.round(d, 2), "img shape", img.shape, img.dtype)
P = np.stack([r[0] for r in rows]); E = np.stack([np.asarray(r[1]) for r in rows])
pr = ((np.stack([proprio27(r[2][None], r[3][None])[0] for r in rows]) - st["pm"]) / st["ps"]).astype(np.float32)
with torch.no_grad():
    zp = m.l1.encode(torch.from_numpy(P)[None], torch.from_numpy(pr)[None])[0]
    ze = m.l1.encode(torch.from_numpy(E.copy())[None], torch.from_numpy(pr)[None])[0]
print("latent |z_h5 - z_env| / |z_h5|:", np.round(((zp - ze).norm(dim=-1) / zp.norm(dim=-1)).numpy(), 3))
print("latent dist between different frames (scale):", round(float(torch.cdist(zp, zp).mean()), 3))
from PIL import Image
Image.fromarray(np.concatenate([np.concatenate([p, e], 0) for p, e in zip(P, E)], 1)).resize((64 * 8 * 3, 128 * 3), 0).save(
    ROOT / "results" / "antmaze" / "joint" / "env_vs_h5.png")
