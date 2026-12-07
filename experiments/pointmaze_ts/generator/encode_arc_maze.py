"""Encode an ARC-AGI-3 maze with long_f05 (7 Dec 2026, user request): the first frame of the public demo game ls20, read
from arcprize.org/tasks/ls20 (64 x 64 grid, ARC colours). The player's 5 x 5 box (orange top, blue bottom) is moved to
every place on the floor where it fits; each frame is drawn at 224 x 224 (nearest neighbour) and encoded by long_f05
(the many-maze model; it never saw an ARC picture). Then, as encode_new_maze.py: PCA of the latents coloured by the box's
real position, position read from the latent (R^2, half fit / half scored), 2-D latent distance vs real distance (rank).

python experiments/pointmaze_ts/generator/encode_arc_maze.py -> results/pointmaze_ts/generator/arc_ls20.png (+ _3d.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from experiments.pointmaze_ts.generator.encode_new_maze import colour
from experiments.pointmaze_ts.generator.maze_generator import OUT

PAL = {"0": "000000", "1": "333333", "2": "666666", "3": "1e93ff", "4": "ffffff", "5": "cccccc", "6": "ff851b", "7": "ffdc00", "8": "f93c31"}
ROWS = Path(__file__).with_name("arc_ls20_level1.txt").read_text().split()


def main():
    G = np.array([[int(ch) for ch in r] for r in ROWS]); assert G.shape == (64, 64)
    box = G[45:50, 34:39].copy(); floor = G.copy(); floor[45:50, 34:39] = 2                # the player, and the frame without it
    rgb = np.array([[int(PAL[str(k)][i:i + 2], 16) for i in (0, 2, 4)] for k in range(9)], np.uint8)
    pos, frames = [], []
    for r in range(0, 60):
        for c in range(0, 60):
            if (floor[r:r + 5, c:c + 5] == 2).all():
                f = floor.copy(); f[r:r + 5, c:c + 5] = box; pos.append((c + 2, 63 - (r + 2)))
                frames.append(np.asarray(Image.fromarray(rgb[f]).resize((224, 224), Image.NEAREST)))
    pos = np.array(pos, np.float32); imgs = np.stack(frames); print(f"{len(pos)} box positions", flush=True)
    from experiments.pointmaze_ts.eval_s2 import load_many
    from experiments.pointmaze_ts.ts_world import World
    W = World(); load_many(W, "long_f05")
    Z = W.encode_frames(imgs, np.zeros((len(imgs), 4), np.float32))                         # the visual latent only uses the picture
    Zc = Z - Z.mean(0); U, S, Vt = np.linalg.svd(Zc, full_matrices=False); P = Zc @ Vt[:2].T; share = (S[:2] ** 2).sum() / (S ** 2).sum()
    rng = np.random.default_rng(0); i = rng.permutation(len(Z)); tr, te = i[: len(i) // 2], i[len(i) // 2:]
    A = np.c_[Zc, np.ones(len(Zc))]; Wt = np.linalg.lstsq(A[tr], pos[tr], rcond=None)[0]
    r2 = 1 - ((A[te] @ Wt - pos[te]) ** 2).sum() / ((pos[te] - pos[te].mean(0)) ** 2).sum()
    from scipy.stats import spearmanr
    j = rng.choice(len(Z), size=(3000, 2)); rho = spearmanr(np.linalg.norm(P[j[:, 0]] - P[j[:, 1]], axis=1), np.linalg.norm(pos[j[:, 0]] - pos[j[:, 1]], axis=1)).correlation
    col = colour(pos)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    ax[0].imshow(rgb[G]); ax[0].set_title("ARC-AGI-3 ls20, level 1 (first frame)")
    ax[1].imshow(rgb[floor], alpha=0.35); ax[1].scatter(pos[:, 0], 63 - pos[:, 1], s=8, c=col); ax[1].set_title(f"{len(pos)} box positions, colour = where")
    ax[2].scatter(*P.T, s=8, c=col); ax[2].set_aspect("equal", "datalim")
    ax[2].set_title(f"long_f05 latent, 2 axes = {share:.0%} of the spread\nposition from latent R² {r2:.3f}; distance rank corr. {rho:.2f}")
    for b in ax:
        b.set_xticks([]); b.set_yticks([])
    fig.tight_layout(); OUT.mkdir(parents=True, exist_ok=True); fig.savefig(OUT / "arc_ls20.png", dpi=110)
    P3 = Zc @ Vt[:3].T; share3 = (S[:3] ** 2).sum() / (S ** 2).sum()
    (OUT / "arc_ls20_3d.json").write_text(json.dumps(dict(seed="ls20", share3=round(float(share3), 3), r2=round(float(r2), 3), p=np.round(P3, 3).tolist(),
        xy=(np.round(pos / 8.0, 2)).tolist(), c=[f"rgb({int(a*255)},{int(b*255)},{int(d*255)})" for a, b, d in col], walls=[])))
    print(OUT / "arc_ls20.png", f"R2 {r2:.3f} spearman {rho:.3f} share {share:.3f}")


if __name__ == "__main__":
    main()
