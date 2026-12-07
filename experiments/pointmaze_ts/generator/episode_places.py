"""Real ball episodes -> System 2's places (7 Dec 2026, user: the maps must come from real transitions, as long_f05's data).

data/many_mazes/<split>.npz (many_mazes.py: real MuJoCo episodes, 20 frames each, a frame every 5 env steps) -> every
frame encoded by long_f05 (train_many.encode, as long_f05 was trained) -> the place (cells_places.npz: the place graph's
32-number view, nearest fine centroid, its place). Saved per episode: the sequence of places, the maze, the states.

python experiments/pointmaze_ts/generator/episode_places.py --split train
python experiments/pointmaze_ts/generator/episode_places.py --split test
-> data/generator/episodes_places_<split>.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.pointmaze_ts.generator.maze_generator import DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--places", default="cells_places.npz")
    a = ap.parse_args()
    import torch
    from experiments.pointmaze_ts.eval_s2 import load_many
    from experiments.pointmaze_ts.train_many import Frames, encode
    from experiments.pointmaze_ts.ts_world import World
    W = World(); load_many(W, "long_f05"); fr = Frames(a.split, W); dv = W.device
    P = np.load(DATA / a.places)
    mean, proj = torch.as_tensor(P["mean"], device=dv), torch.as_tensor(P["proj"], device=dv)
    Cf, f2p = torch.as_tensor(P["fine_centroids"], device=dv), torch.as_tensor(P["fine_to_code"], device=dv); sq = (Cf ** 2).sum(1)
    E, T = fr.S.shape[:2]; codes = np.empty((E, T), np.int32)
    for e0 in range(0, E, 200):
        e = torch.arange(e0, min(e0 + 200, E), device=dv); ee, tt = e.repeat_interleave(T), torch.arange(T, device=dv).repeat(len(e))
        y = (encode(W.wm, fr, ee, tt) - mean) @ proj.T
        codes[e0:e0 + len(e)] = f2p[(sq[None] - 2 * y @ Cf.T).argmin(1)].view(len(e), T).cpu().numpy()
        if (e0 // 200) % 20 == 0:
            print(f"  {e0 + len(e)}/{E} episodes", flush=True)
    out = DATA / f"episodes_places_{a.split}.npz"
    np.savez(out, codes=codes, maze=fr.maze.cpu().numpy(), names=fr.names, states=fr.S.astype(np.float32))
    v = [len([c for k, c in enumerate(r) if k == 0 or c != r[k - 1]]) for r in codes]
    print(f"saved {out.name}: {E} episodes x {T} frames; places visited per episode: median {np.median(v):.0f}", flush=True)


if __name__ == "__main__":
    main()
