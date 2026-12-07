"""Pictures of the maps the maze VAE writes (7 Dec 2026). For a few held-out mazes: the true map (its own place graph's
places in the shared 32-number view, links = counted moves), and the VAE's map from what 3 and from what 30 real episodes
showed (seen places dark, written places blue, links = 4 nearest), and the nearest training maze. Each row is flattened
to 2-D by a PCA of that maze's true places, the same for all its panels.

python experiments/pointmaze_ts/generator/vae_maps_fig.py -> results/pointmaze_ts/generator/vae_maps.png
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.pointmaze_ts.generator.maze_generator import DATA, OUT
from experiments.pointmaze_ts.generator.maze_vae import build, complete, knn_links, load, seen_set


def main():
    dv = torch.device("cuda"); ck = torch.load(DATA / "maze_vae.pt", map_location=dv); net = build(ck["Z"]).to(dv); net.load_state_dict(ck["model"]); net.eval()
    TR = load("train300")[:270]; TE = [m for m in load("test200") if m["name"].startswith("rand")]
    rng = np.random.default_rng(4); pick = [TE[i] for i in (0, 7, 15, 30)]
    fig, ax = plt.subplots(len(pick), 4, figsize=(17, 4.2 * len(pick)))

    def draw(a, X, L, col, seen=None, title=""):
        for i, j in zip(*np.nonzero(np.triu(L))):
            a.plot(*X[[i, j]].T, color="0.75", lw=0.8, zorder=1)
        a.scatter(*X.T, s=26, color=col, zorder=2, edgecolor="white", linewidth=0.4)
        if seen is not None and len(seen):
            a.scatter(*seen.T, s=40, color="#14110f", zorder=3, edgecolor="white", linewidth=0.5)
        a.set_title(title, fontsize=11); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal", "datalim")

    for r, pm in enumerate(pick):
        T = pm["pts"]; mu = T.mean(0); _u, _s, Vt = np.linalg.svd(T - mu, full_matrices=False); P2 = lambda X: (X - mu) @ Vt[:2].T
        draw(ax[r, 0], P2(T), pm["links"], "#7a7f8c", title=f"{pm['name']}: true map, {len(T)} places")
        for c, k in ((1, 3), (2, 30)):
            s = seen_set(pm, rng, k); S_ = T[s]; D_ = complete(net, S_, dv, mean=True)[0]
            D_ = D_[np.sqrt(((D_[:, None] - S_[None]) ** 2).sum(-1)).min(1) > 1.12] if len(D_) else D_
            M = np.vstack([S_, D_]) if len(D_) else S_
            draw(ax[r, c], P2(M), knn_links(M), "#1d2bd8", seen=P2(S_), title=f"VAE after {k} episodes: {len(S_)} seen + {len(D_)} written")
        s = seen_set(pm, rng, 3); fit = [np.mean(((T[s][:, None] - m["pts"][None]) ** 2).sum(-1).min(1)) for m in TR]; NN = TR[int(np.argmin(fit))]
        draw(ax[r, 3], P2(NN["pts"]), knn_links(NN["pts"]), "#b4532a", title=f"nearest training maze ({len(NN['pts'])} places)")
    fig.suptitle("Maps the maze VAE writes (held-out mazes; dark = places the agent has seen, blue = written by the VAE)", fontsize=13)
    fig.tight_layout(); OUT.mkdir(parents=True, exist_ok=True); fig.savefig(OUT / "vae_maps.png", dpi=110); print(OUT / "vae_maps.png")


if __name__ == "__main__":
    main()
