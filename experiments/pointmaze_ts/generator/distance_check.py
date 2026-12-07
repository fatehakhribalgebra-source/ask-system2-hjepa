"""Does distance mark the links? (VAE design, open point 1, 7 Dec 2026)

For every held-out maze's own place graph (place_maps_test200.pkl: PlaceGraph per maze from 200 real episodes, long_f05):
distance between two places' exemplar latents vs whether the place graph counted a move between them (either way).
Views: the raw 384 latent, and one shared 32-number SVD view (whitened PCA fitted on the TRAINING episodes' latents, the
view the VAE will write points in). AUC of "closer = linked", and the threshold tau that best separates them (the one
used to make links from distance), with its share right, precision and recall.

python experiments/pointmaze_ts/generator/distance_check.py
-> data/generator/s2view.npz (mean, proj), results/pointmaze_ts/generator/distance_check.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.pointmaze_ts.generator.maze_generator import DATA, OUT


def auc(y, s):
    r = np.argsort(np.argsort(s)) + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1))


def main():
    vpath = DATA / "s2view.npz"
    if not vpath.exists():                                                                  # one shared view, from training latents only
        Z = np.load(DATA / "latents_ep_train300.npy", mmap_mode="r"); rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(Z.shape[0] * Z.shape[1], size=200000, replace=False))
        X = np.asarray(Z.reshape(-1, 384)[idx], np.float64); mean = X.mean(0)
        ev, V = np.linalg.eigh(np.cov((X - mean).T)); proj = (V[:, ::-1][:, :32] / np.sqrt(ev[::-1][:32])).T
        np.savez(vpath, mean=mean.astype(np.float32), proj=proj.astype(np.float32), var_kept=float(ev[::-1][:32].sum() / ev.sum()))
    S = np.load(vpath); mean, proj = S["mean"], S["proj"]
    PM = pickle.load(open(DATA / "place_maps_test200.pkl", "rb")); res = {}
    for view in ("raw384", "s2view32"):
        Y, D = [], []
        for pm in PM:
            X = pm["exemplar"].astype(np.float32)
            if view == "s2view32":
                X = (X - mean) @ proj.T
            n0 = pm["n0"]; K = len(X); link = (n0 + n0.T) > 0
            d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); iu = np.triu_indices(K, 1)
            Y.append(link[iu]); D.append(d[iu] / np.median(d[iu]))                          # distance in units of the maze's median distance
        y, d = np.concatenate(Y), np.concatenate(D)
        best = max(((float(t), float(((d < t) == y).mean())) for t in np.quantile(d, np.linspace(0.01, 0.6, 60))), key=lambda x: x[1])
        t = best[0]; pred = d < t
        res[view] = dict(pairs=int(len(y)), share_linked=round(float(y.mean()), 3), auc_closer_is_linked=round(auc(y, -d), 4),
                         tau_in_median_distances=round(t, 3), right_at_tau=round(best[1], 4), always_unlinked=round(float(1 - y.mean()), 4),
                         precision=round(float(y[pred].mean()), 4), recall=round(float(pred[y].mean()), 4))
    res["s2view_variance_kept"] = round(float(S["var_kept"]), 4)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "distance_check.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
