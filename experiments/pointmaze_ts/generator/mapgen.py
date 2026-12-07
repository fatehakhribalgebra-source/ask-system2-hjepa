"""A GPT that writes System 2's map itself (user, 7 Dec evening). The map is made the way System 2 makes it
(system2/place_graph.py): walks of real states (cell frames -> long_f05 latent -> place), runs of one place collapse into
one visit, and every place-to-place step that happened is counted. A link that never happened is no route. No rule
about walls is used anywhere.

One sentence = one maze's map: START, (i, j, c), (i, j, c), ..., END, every counted link i -> j once, in a new random order
each time, c = the count in 4 bins (1, 2-3, 4-7, 8+). At use the agent's own counted links are the prompt and the GPT
writes the rest of the map. Token ids: places 0..K-1, count bins K..K+3, START = K+4, END = K+5 (network of places.model).

Training maps: per training maze, MAPS_PER_MAZE maps, each counted from WALKS walks of STEPS cell steps (a step goes to a
random open neighbouring cell; each cell is seen as one of its renders). The true map of a test maze, for scoring only,
is counted the same way from many more walks.

python experiments/pointmaze_ts/generator/mapgen.py train --view places
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.pointmaze_ts.generator.maze_generator import DATA, graphs, tag
from experiments.pointmaze_ts.generator.places import model

WALKS, STEPS, MAPS_PER_MAZE = 4, 64, 8
BINS = (1, 2, 4, 8)


def visits(codes):
    return [int(c) for k, c in enumerate(codes) if k == 0 or c != codes[k - 1]]


def count_map(g, rng, walks=WALKS, steps=STEPS):
    """place_graph counting over walks of real states in one maze -> {(i, j): count}"""
    m = {}
    for _ in range(walks):
        codes, _p = g.walk(rng, steps); v = visits(codes)
        for i, j in zip(v[:-1], v[1:]):
            m[(i, j)] = m.get((i, j), 0) + 1
    return m


def bin_of(c):
    return int(np.searchsorted(BINS, c, side="right") - 1)


def sentence(m, K, rng, L):
    keys = list(m); order = rng.permutation(len(keys)); s = np.full(L, K + 5, np.int64); s[0] = K + 4
    body = np.array([t for k in order for t in (keys[k][0], keys[k][1], K + bin_of(m[keys[k]]))], np.int64)[: L - 2]
    s[1:1 + len(body)] = body
    return s


def episode_maps(codes, rng, per_map=5, n_maps=MAPS_PER_MAZE):
    """real episodes of one maze (rows of places) -> maps, each counted from per_map random episodes (place_graph counting)"""
    out = []
    for _ in range(n_maps):
        m = {}
        for r in codes[rng.choice(len(codes), size=min(per_map, len(codes)), replace=False)]:
            v = visits(r)
            for i, j in zip(v[:-1], v[1:]):
                m[(i, j)] = m.get((i, j), 0) + 1
        out.append(m)
    return out


def stage_train(a):
    import torch
    import torch.nn.functional as F_
    torch.manual_seed(0); dv = torch.device("cuda"); rng = np.random.default_rng(0)
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"])
    if a.source == "placemaps":                                                             # per-maze place graphs (place_maps.py), written in shared names
        import pickle
        PM = pickle.load(open(DATA / "place_maps_train300.pkl", "rb")); K = int(np.load(DATA / "names.npz")["centroids"].shape[0])

        def named_maps(pm, n_maps, per=100):
            out = []
            for _ in range(n_maps):
                m = {}
                for r in pm["episodes"][rng.choice(len(pm["episodes"]), size=min(per, len(pm["episodes"])), replace=False)]:
                    v = visits(r)
                    for p, q in zip(v[:-1], v[1:]):
                        i, j = int(pm["name_of_place"][p]), int(pm["name_of_place"][q])
                        if i != j:
                            m[(i, j)] = m.get((i, j), 0) + 1
                out.append(m)
            return out
        Mtr = [named_maps(pm, MAPS_PER_MAZE) for pm in PM[:270]]; Mdv = [named_maps(pm, 1)[0] for pm in PM[270:]]
    elif a.source == "episodes":                                                              # real ball episodes (many_mazes.py), as long_f05's data
        E = np.load(DATA / "episodes_places_train.npz"); codes, maze = E["codes"], E["maze"]
        by = [codes[maze == m] for m in range(int(maze.max()) + 1)]
        Mtr = [episode_maps(c, rng) for c in by[:1900]]; Mdv = [episode_maps(c, rng, n_maps=1)[0] for c in by[1900:]]
    else:                                                                                   # superseded: picture walks over cells
        G = graphs(cells, "train"); Mtr = [[count_map(g, rng) for _ in range(MAPS_PER_MAZE)] for g in G[:1900]]; Mdv = [count_map(g, rng) for g in G[1900:]]
    Mtr = [[m for m in ms if m] or [{(0, 0): 1}] for ms in Mtr]; Mdv = [m for m in Mdv if m]
    nl = np.array([len(m) for ms in Mtr for m in ms]); L = int(3 * nl.max() + 2)
    print(f"links per map: median {np.median(nl):.0f}, max {nl.max()}; sentence length {L}", flush=True)
    dev = torch.as_tensor(np.stack([sentence(m, K, rng, L) for m in Mdv for _ in range(4)]), device=dv)
    net = model(K, ctx=L).to(dv); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))

    def loss_of(x):
        lg = net(x[:, :-1]).float(); ce = F_.cross_entropy(lg.flatten(0, 1), x[:, 1:].flatten(), reduction="none").view(len(x), -1)
        keep = (x[:, :-1] != K + 5).float(); return (ce * keep).sum() / keep.sum()
    best, t0 = (np.inf, None, 0), time.time()
    for s in range(1, a.steps + 1):
        x = torch.as_tensor(np.stack([sentence(Mtr[i][rng.integers(len(Mtr[i]))], K, rng, L) for i in rng.integers(len(Mtr), size=a.batch)]), device=dv)
        with torch.autocast("cuda", torch.bfloat16):
            loss = loss_of(x)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if s % 500 == 0 or s == a.steps:
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                dl = float(np.mean([loss_of(dev[i:i + 100]).item() for i in range(0, len(dev), 100)]))
            net.train()
            if dl < best[0]:
                best = (dl, {k: v.detach().clone() for k, v in net.state_dict().items()}, s)
            print(f"  step {s}: train {loss.item():.3f}  dev {dl:.3f}  {time.time() - t0:.0f} s", flush=True)
    print(f"kept step {best[2]} (dev {best[0]:.3f})", flush=True)
    fname = "mapgen_names.pt" if a.source == "placemaps" else f"mapgen_s2_{tag(a)}{'_ep' if a.source == 'episodes' else ''}.pt"
    torch.save(dict(model=best[1], step=best[2], K=K, L=L, source=a.source), DATA / fname)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train"])
    ap.add_argument("--view", default="places")
    ap.add_argument("--family", default="random")
    ap.add_argument("--renders", default="centre")
    ap.add_argument("--source", default="episodes", choices=["placemaps", "episodes", "walks"], help="placemaps: per-maze place graphs from 200 real episodes (place_maps.py); ""episodes: real ball episodes (many_mazes.py); walks: picture walks over cells (superseded)")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    dict(train=stage_train)[a.stage](a)
