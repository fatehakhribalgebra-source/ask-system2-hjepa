"""Encode a brand-new maze with long_f05 and show where the latent puts its states (7 Dec 2026, user request).

A random maze from a seed no training or held-out maze used; the ball at many random spots in every free cell (still,
speed 0), each picture encoded by long_f05 (the many-maze model); the latents flattened to 2-D by PCA; colour = real
position (as latent_layouts.png). Also: how well 2-D distance in the latent follows real distance (Spearman), and a
straight-line readout of the position from the full latent (R^2, fitted on half the points, scored on the other half).

python experiments/pointmaze_ts/generator/encode_new_maze.py [--seed 777001] -> results/pointmaze_ts/generator/new_maze_<seed>.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.pointmaze_ts.generator.maze_generator import MID, OUT, train_mazes
from experiments.pointmaze_ts.many_mazes import Sim, held_out, key, random_maze


def colour(xy):
    u = (xy - xy.min(0)) / (np.ptp(xy, 0) + 1e-9)
    return np.c_[0.15 + 0.8 * u[:, 0], 0.25 + 0.55 * (1 - u[:, 1]), 0.85 - 0.6 * u[:, 0]].clip(0, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=777001); ap.add_argument("--per-cell", type=int, default=40); a = ap.parse_args()
    known = {key(w) for w in held_out().values()} | {key(w) for w in train_mazes()}
    rng = np.random.default_rng(a.seed); w = random_maze(rng)
    while key(w) in known:
        w = random_maze(rng)
    sim = Sim(); sim.set_maze(w); cells = np.argwhere(~w)
    xy = np.concatenate([c + MID + rng.uniform(-0.35, 0.35, (a.per_cell, 2)) for c in cells]).astype(np.float32)
    imgs = np.stack([sim.image(p) for p in xy]); pic = sim.image([1.0, 1.0], ball=False)
    from experiments.pointmaze_ts.eval_s2 import load_many
    from experiments.pointmaze_ts.ts_world import World
    W = World(); load_many(W, "long_f05")
    Z = W.encode_frames(imgs, np.c_[xy, np.zeros_like(xy)])
    Zc = Z - Z.mean(0); U, S, Vt = np.linalg.svd(Zc, full_matrices=False); P = Zc @ Vt[:2].T; share = (S[:2] ** 2).sum() / (S ** 2).sum()
    i = rng.permutation(len(Z)); tr, te = i[: len(i) // 2], i[len(i) // 2:]
    A = np.c_[Zc, np.ones(len(Zc))]; Wt = np.linalg.lstsq(A[tr], xy[tr], rcond=None)[0]; r2 = 1 - ((A[te] @ Wt - xy[te]) ** 2).sum() / ((xy[te] - xy[te].mean(0)) ** 2).sum()
    from scipy.stats import spearmanr
    j = rng.choice(len(Z), size=(3000, 2)); rho = spearmanr(np.linalg.norm(P[j[:, 0]] - P[j[:, 1]], axis=1), np.linalg.norm(xy[j[:, 0]] - xy[j[:, 1]], axis=1)).correlation
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4)); col = colour(xy)
    ax[0].imshow(pic); ax[0].set_title(f"a new maze (seed {a.seed}), the camera's picture")
    for (x, y) in np.argwhere(w):
        ax[1].add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color="#3b3f45"))
    ax[1].scatter(*xy.T, s=6, c=col); ax[1].set_xlim(-0.5, 7.5); ax[1].set_ylim(-0.5, 7.5); ax[1].set_aspect("equal")
    ax[1].set_title(f"{len(xy)} ball positions, colour = where")
    ax[2].scatter(*P.T, s=6, c=col); ax[2].set_aspect("equal", "datalim")
    ax[2].set_title(f"long_f05 latent, 2 axes = {share:.0%} of the spread\nposition from latent R² {r2:.3f}; distance rank corr. {rho:.2f}")
    for b in ax:
        b.set_xticks([]); b.set_yticks([])
    fig.tight_layout(); OUT.mkdir(parents=True, exist_ok=True); out = OUT / f"new_maze_{a.seed}.png"; fig.savefig(out, dpi=110)
    print(out, f"R2 {r2:.3f} spearman {rho:.3f} share {share:.3f}")
    P3 = Zc @ Vt[:3].T; share3 = (S[:3] ** 2).sum() / (S ** 2).sum()                        # first 3 axes, for the 3-D page
    import json
    (OUT / f"new_maze_{a.seed}_3d.json").write_text(json.dumps(dict(seed=a.seed, share3=round(float(share3), 3), r2=round(float(r2), 3),
        p=np.round(P3, 3).tolist(), xy=np.round(xy, 2).tolist(), c=[f"rgb({int(r*255)},{int(g*255)},{int(b*255)})" for r, g, b in col],
        walls=np.argwhere(w).tolist())))


if __name__ == "__main__":
    main()
