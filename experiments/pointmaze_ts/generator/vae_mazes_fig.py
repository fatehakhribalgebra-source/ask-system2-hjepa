"""The real mazes behind vae_maps.png (7 Dec 2026): for each held-out maze, the simulator's picture, and its true place
graph drawn at the places' real positions (the mean ball position of each place over its 200 real episodes, from the
states of many_mazes test200), links = counted moves.

python experiments/pointmaze_ts/generator/vae_mazes_fig.py -> results/pointmaze_ts/generator/vae_mazes.png
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.pointmaze_ts.generator.maze_generator import DATA, OUT, test_mazes
from experiments.pointmaze_ts.many_mazes import Sim

PICK = ("rand00", "rand07", "rand15", "rand30")


def main():
    sim = Sim(); names, walls = test_mazes("random"); W = dict(zip(names, walls))
    D = np.load(ROOT / "data" / "many_mazes" / "test200.npz"); maze, states, mnames = D["maze"], D["states"], [str(x) for x in D["names"]]
    PM = {pm["name"]: pm for pm in pickle.load(open(DATA / "place_maps_test200.pkl", "rb"))}
    fig, ax = plt.subplots(len(PICK), 2, figsize=(9, 4.4 * len(PICK)))
    for r, nm in enumerate(PICK):
        sim.set_maze(W[nm]); img = sim.image([1.0, 1.0], ball=False); ax[r, 0].imshow(img); ax[r, 0].set_title(f"{nm}: the real maze", fontsize=11)
        pm = PM[nm]; m = mnames.index(nm); ep = np.flatnonzero(maze == m); ep = ep[np.random.default_rng(m).permutation(len(ep))]   # the order place_maps.py used
        xy = states[ep][:, :, :2].reshape(-1, 2); lab = pm["episodes"].reshape(-1)
        pos = np.array([xy[lab == k].mean(0) if (lab == k).any() else [np.nan, np.nan] for k in range(pm["K"])])
        w = W[nm]; a = ax[r, 1]
        for (x, y) in np.argwhere(w):
            a.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color="#3b3f45"))
        L = (pm["n0"] + pm["n0"].T) > 0
        for i, j in zip(*np.nonzero(np.triu(L, 1))):
            a.plot(*pos[[i, j]].T, color="#7a7f8c", lw=0.8)
        a.scatter(*pos.T, s=22, color="#1d2bd8", zorder=3)
        a.set_xlim(-0.5, 7.5); a.set_ylim(-0.5, 7.5); a.set_aspect("equal"); a.set_title(f"its true place graph at real positions ({pm['K']} places)", fontsize=11)
        for b in ax[r]:
            b.set_xticks([]); b.set_yticks([])
    fig.tight_layout(); OUT.mkdir(parents=True, exist_ok=True); fig.savefig(OUT / "vae_mazes.png", dpi=110); print(OUT / "vae_mazes.png")


if __name__ == "__main__":
    main()
