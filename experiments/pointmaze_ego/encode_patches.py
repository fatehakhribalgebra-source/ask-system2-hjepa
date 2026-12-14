"""DINOv2 ViT-S/14 patch tokens as the lab's world model sees them (temporal-straightening), every 5th frame. 14 Dec 2026.

Lab input: pixels normalised with mean = std = 0.5, resized 224 -> 196, x_norm_patchtokens (14 x 14 x 384), no CLS.
Our model step is 5 env steps, so frames t = 0, 5, 10, ... of each 400-step episode: 80 states per episode.
python experiments/pointmaze_ego/encode_patches.py --data data/pointmaze_ego/large_obj_val
-> <data>/patch14_s5.bin, raw fp16 (episodes, 80, 196, 384), 12 MB per episode; patch14_s5.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np
import torch
import torchvision.transforms.functional as TF

from experiments.mouse.encode_dino import load_dino

SKIP, T = 5, 80


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    d = ROOT / a.data
    dino, n, t0 = load_dino("cuda"), 0, time.time()
    tmp = d / "patch14_s5.tmp"
    with open(tmp, "wb") as f:
        for s in sorted(d.glob("w*.h5")):                  # same shard order as the other features
            with h5py.File(s, "r") as h:
                ln = SKIP * T                                   # pieces of 80 states (a long drive becomes many pieces)
                for o in range(0, int(h.attrs["n_frames"]) // ln * ln, ln):
                    x = torch.from_numpy(np.stack([h["pixels"][i] for i in range(o, o + ln, SKIP)])).cuda().permute(0, 3, 1, 2).float() / 255
                    x = TF.resize((x - 0.5) / 0.5, [196, 196], antialias=True)
                    with torch.autocast("cuda", torch.bfloat16):
                        z = dino.forward_features(x)["x_norm_patchtokens"]
                    assert z.shape == (T, 196, 384)
                    f.write(z.half().cpu().numpy().tobytes())
                    n += 1
                    if n % 100 == 0:
                        print(f"{n} episodes, {n * T / (time.time() - t0):.0f} frames/s", flush=True)
    tmp.replace(d / "patch14_s5.bin")
    json.dump(dict(episodes=n, states=T, skip=SKIP, tokens=196, dim=384), open(d / "patch14_s5.json", "w"))
    print(f"done {n} episodes in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
