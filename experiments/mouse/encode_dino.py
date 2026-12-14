"""Frozen DINOv2 ViT-S/14 features of every mouse frame, cached once (stage A of level-1 training, 9 Dec 2026).

Per frame: CLS token + 2 x 2 grid of mean-pooled patch tokens = 5 x 384 = 1920 numbers, fp16 (3.75 KB/frame).
The grid keeps where things are in the view (left / right, near / far), which the CLS token alone can blur.

python experiments/mouse/encode_dino.py --data data/mouse/maze0_train
-> <data>/dino_s14_g2.npy (N_total, 1920) fp16 + dino_s14_g2.json (shard order and offsets)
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
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_dino(dv):
    local = ROOT / "third_party" / "dinov2"                    # a git clone avoids torch.hub's GitHub API rate limit
    if local.exists():
        m = torch.hub.load(str(local), "dinov2_vits14", source="local", verbose=False)
    else:
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    return m.to(dv).eval()


@torch.no_grad()
def features(dino, px, dv, grid=2):
    """px: uint8 (N, 224, 224, 3) -> (N, (1 + grid^2) * 384) float."""
    x = torch.from_numpy(px).to(dv).permute(0, 3, 1, 2).float() / 255
    x = (x - MEAN.to(dv)) / STD.to(dv)
    with torch.autocast("cuda", torch.bfloat16):
        out = dino.forward_features(x)
    cls = out["x_norm_clstoken"].float()
    pt = out["x_norm_patchtokens"].float()                     # (N, 256, 384), 16 x 16 patches
    n = int(pt.shape[1] ** 0.5)
    g = F.adaptive_avg_pool2d(pt.transpose(1, 2).reshape(len(pt), -1, n, n), grid)   # (N, 384, grid, grid)
    return torch.cat([cls, g.flatten(2).transpose(1, 2).flatten(1)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    d = ROOT / a.data
    shards = sorted(d.glob("w*.h5"))
    dv = "cuda"
    dino = load_dino(dv)
    sizes = []
    for s in shards:
        with h5py.File(s, "r") as h:
            sizes.append(int(h.attrs.get("n_frames", len(h["eating"]))))
    total = sum(sizes)
    out = np.lib.format.open_memmap(d / "dino_s14_g2.npy", "w+", np.float16, (total, 1920))
    off, t0 = 0, time.time()
    for s, n in zip(shards, sizes):
        with h5py.File(s, "r") as h:
            for i in range(0, n, a.batch):
                j = min(n, i + a.batch)
                out[off + i:off + j] = features(dino, h["pixels"][i:j], dv).cpu().numpy().astype(np.float16)
                if (i // a.batch) % 100 == 0:
                    done = off + j
                    print(f"{s.name} {j}/{n}  total {done}/{total}  {done / (time.time() - t0):.0f} frames/s", flush=True)
        off += n
    out.flush()
    json.dump(dict(shards=[s.name for s in shards], sizes=sizes, offsets=list(np.cumsum([0] + sizes[:-1]).tolist()),
                   dim=1920, model="dinov2_vits14", grid=2), open(d / "dino_s14_g2.json", "w"), indent=1)
    print(f"done {total} frames in {time.time() - t0:.0f} s -> {d / 'dino_s14_g2.npy'}")


if __name__ == "__main__":
    main()
