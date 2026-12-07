"""Per-maze System 2 maps, made exactly as the map of the original maze (user, 7 Dec: option A, 300 mazes x 200 episodes).

For every maze: its real ball episodes (many_mazes.py, split train300 / test200) -> long_f05 latents (train_many.encode) ->
system2.place_graph.PlaceGraph(dwell=True, merge=True).fit on that maze alone (its own 32-number SVD view, fine k-means
K0 = 256, Bayesian model reduction merge, K by held-out likelihood on 10 % of its episodes) -> places, dwell-collapsed
transition counts n0, one real exemplar latent per place.

To let one GPT write every maze's map, each place also gets a NAME shared by all mazes: the nearest of NAMES centroids of
a k-means on the raw long_f05 latents of all training episodes (the raw latent is mostly where the ball is, so a name
means about the same spot in every maze). The name is only a word for the GPT; the places themselves are per maze.

python experiments/pointmaze_ts/generator/place_maps.py --split train300
python experiments/pointmaze_ts/generator/place_maps.py --split test200
-> data/generator/latents_ep_<split>.npy (fp16), place_maps_<split>.pkl, names.npz (from train300)
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.pointmaze_ts.generator.maze_generator import DATA

NAMES = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train300")
    a = ap.parse_args()
    import torch
    lat_path = DATA / f"latents_ep_{a.split}.npy"
    D = np.load(ROOT / "data" / "many_mazes" / f"{a.split}.npz")
    maze, names = D["maze"], D["names"]; E, T = D["states"].shape[:2]; del D
    if not lat_path.exists():                                                               # encode every frame once (fp16 on disk)
        from experiments.pointmaze_ts.eval_s2 import load_many
        from experiments.pointmaze_ts.train_many import Frames, encode
        from experiments.pointmaze_ts.ts_world import World
        W = World(); load_many(W, "long_f05"); fr = Frames(a.split, W); dv = W.device; Z = np.empty((E, T, 384), np.float16); t0 = time.time()
        for e0 in range(0, E, 500):
            e = torch.arange(e0, min(e0 + 500, E), device=dv); ee, tt = e.repeat_interleave(T), torch.arange(T, device=dv).repeat(len(e))
            Z[e0:e0 + len(e)] = encode(W.wm, fr, ee, tt).view(len(e), T, -1).cpu().numpy().astype(np.float16)
            if (e0 // 500) % 20 == 0:
                print(f"  encoded {e0 + len(e)}/{E} episodes, {time.time() - t0:.0f} s", flush=True)
        np.save(lat_path, Z); del fr, W; torch.cuda.empty_cache()
    Z = np.load(lat_path, mmap_mode="r")
    from system2.place_graph import PlaceGraph, kmeans_torch
    npath = DATA / "names.npz"
    if not npath.exists():                                                                  # the shared names, from the training episodes only
        assert a.split.startswith("train"), "make the names from the training split first"
        rng = np.random.default_rng(0); idx = rng.choice(E * T, size=min(200000, E * T), replace=False)
        C, _ = kmeans_torch(np.asarray(Z.reshape(-1, 384)[np.sort(idx)], np.float32), NAMES, seed=0); np.savez(npath, centroids=C)
    Cn = np.load(npath)["centroids"].astype(np.float32); sqn = (Cn ** 2).sum(1)
    name_of = lambda z: (sqn[None] - 2 * np.asarray(z, np.float32) @ Cn.T).argmin(1)
    out, t0 = [], time.time()
    for m in range(int(maze.max()) + 1):
        ep = np.flatnonzero(maze == m)
        if len(ep) < 20:
            continue
        rng = np.random.default_rng(m); ep = ep[rng.permutation(len(ep))]; dev, tr = ep[: len(ep) // 10], ep[len(ep) // 10:]
        Ztr = np.asarray(Z[tr], np.float32).reshape(-1, 384); Zdv = np.asarray(Z[dev], np.float32).reshape(-1, 384)
        pg = PlaceGraph(dwell=True, merge=True).fit(Ztr, np.repeat(np.arange(len(tr)), T), Zdv, np.repeat(np.arange(len(dev)), T))
        lab_ep = pg.f2p[pg.fine_of(np.asarray(Z[ep], np.float32).reshape(-1, 384))].reshape(len(ep), T)   # every episode as places
        out.append(dict(maze=m, name=str(names[m]), K=int(pg.K), n0=pg.n0.astype(np.int32), name_of_place=name_of(Ztr[pg.ex_idx]).astype(np.int32),
                        exemplar=Ztr[pg.ex_idx].astype(np.float16), episodes=lab_ep.astype(np.int16), merge_curve=pg.merge_curve))
        if len(out) % 25 == 0:
            ks = [o["K"] for o in out]
            print(f"  {len(out)} mazes, places per maze median {np.median(ks):.0f} (min {min(ks)}, max {max(ks)}), {time.time() - t0:.0f} s", flush=True)
    with open(DATA / f"place_maps_{a.split}.pkl", "wb") as f:
        pickle.dump(out, f)
    ks = [o["K"] for o in out]; nm = [len(set(o["name_of_place"].tolist())) / o["K"] for o in out]
    print(f"saved place_maps_{a.split}.pkl: {len(out)} mazes; places per maze median {np.median(ks):.0f}; distinct names per place {np.mean(nm):.2f}", flush=True)


if __name__ == "__main__":
    main()
