"""A GPT that writes System 2's map itself (user, 7 Dec evening): one sentence = one maze's graph of places and links.

Sentence: START, (i, j, OPEN|BLOCKED), (i, j, OPEN|BLOCKED), ..., END. i, j are place codes (System 2's places,
cells_places.npz); a fact exists for every pair of places of the maze with cells at most 2 apart on the grid (the pairs a
walker can try), OPEN if an open path of at most 2 cells joins them (map_test.true_links). The facts come in a new random
order every time, so at use any facts the agent has seen can be the prompt and the GPT completes the rest of the map.
Token ids: places 0..K-1, OPEN = K, BLOCKED = K+1, START = K+2, END = K+3 (same network as places.model).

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

from experiments.pointmaze_ts.generator.map_test import true_links
from experiments.pointmaze_ts.generator.maze_generator import DATA, graphs, tag
from experiments.pointmaze_ts.generator.places import dist_table, model


def facts_of(G):
    out = []
    for g in G:
        tl, _pc = true_links(g, *dist_table(g)); out.append(np.array([(i, j, int(v)) for (i, j), v in tl.items()], np.int64).reshape(-1, 3))
    return [f for f in out if len(f)]


def sentence(F, K, rng, L):
    """facts in a random order -> START i j o ... END, padded with END to length L"""
    f = F[rng.permutation(len(F))]; s = np.full(L, K + 3, np.int64); s[0] = K + 2
    body = np.stack([f[:, 0], f[:, 1], np.where(f[:, 2] == 1, K, K + 1)], 1).ravel()[: L - 2]; s[1:1 + len(body)] = body
    return s


def stage_train(a):
    import torch
    import torch.nn.functional as F_
    torch.manual_seed(0); dv = torch.device("cuda"); rng = np.random.default_rng(0)
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"]); G = graphs(cells, "train")
    Ftr, Fdv = facts_of(G[:1900]), facts_of(G[1900:])
    nf = np.array([len(f) for f in Ftr]); L = int(3 * nf.max() + 2)
    print(f"facts per maze: median {np.median(nf):.0f}, max {nf.max()}; share open {np.mean(np.concatenate([f[:, 2] for f in Ftr])):.3f}; sentence length {L}", flush=True)
    dev = torch.as_tensor(np.stack([sentence(f, K, rng, L) for f in Fdv for _ in range(4)]), device=dv)
    net = model(K, ctx=L).to(dv); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    pos = torch.arange(L - 1, device=dv); is_o = (pos % 3 == 2)                               # targets at sentence index 1.. : i, j, o, i, j, o

    def loss_of(x):
        lg = net(x[:, :-1]).float(); ce = F_.cross_entropy(lg.flatten(0, 1), x[:, 1:].flatten(), reduction="none").view(len(x), -1)
        keep = (x[:, :-1] != K + 3).float()                                                   # nothing after END
        return (ce * keep).sum() / keep.sum(), (ce * keep * is_o).sum() / (keep * is_o).sum()
    best, t0 = (np.inf, None, 0), time.time()
    for s in range(1, a.steps + 1):
        x = torch.as_tensor(np.stack([sentence(Ftr[i], K, rng, L) for i in rng.integers(len(Ftr), size=a.batch)]), device=dv)
        with torch.autocast("cuda", torch.bfloat16):
            loss = loss_of(x)[0]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if s % 500 == 0 or s == a.steps:
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                dl = np.mean([[v.item() for v in loss_of(dev[i:i + 100])] for i in range(0, len(dev), 100)], 0)
            net.train()
            if dl[0] < best[0]:
                best = (dl[0], {k: v.detach().clone() for k, v in net.state_dict().items()}, s)
            print(f"  step {s}: train {loss.item():.3f}  dev {dl[0]:.3f} (open/blocked tokens {dl[1]:.3f} nats)  {time.time() - t0:.0f} s", flush=True)
    print(f"kept step {best[2]} (dev {best[0]:.3f})", flush=True)
    torch.save(dict(model=best[1], step=best[2], K=K, L=L), DATA / f"mapgen_{tag(a)}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train"])
    ap.add_argument("--view", default="places")
    ap.add_argument("--family", default="random")
    ap.add_argument("--renders", default="centre")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    dict(train=stage_train)[a.stage](a)
