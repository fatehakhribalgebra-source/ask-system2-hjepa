"""Maze generator with the move in the walk (7 Dec 2026, afternoon). Same codebook (cells_<view>.npz), same mazes, same
three checks as maze_generator.py; only the walks change.

Why: in maze_generator.py the walks are codes only. On the raw-view codebook the generator passed checks 1 and 2, but its
own uncertainty was almost the same whether the next place was new or already visited (entropy 3.35 vs 3.21 nats):
most of what it could not know was which way the random walker would turn, not what the maze is like. Agreed in the
morning: add the move only if a check shows it is needed. Check 3 showed it.

Walk here: code, move, code, move, ... The walker pushes in one of the 4 directions at random; into a wall it stays in
its cell (as the simulator does), and the next code is a new render of the same cell. The generator predicts only the
codes. Given the move, the outcome is what the maze decides (open or wall), plus which of the J renders is seen; so the
generator's entropy minus the oracle's entropy is what it does not know about THIS maze: C5 panel 4 of
everything_in_drawings.html (open / wall per move), and the information-gain term of G one move ahead (Friston et al.
2512.21129).

python experiments/pointmaze_ts/generator/maze_generator_moves.py train [--view raw]  -> data/generator/genmv_<view>.pt
python experiments/pointmaze_ts/generator/maze_generator_moves.py check [--view raw]  -> results/pointmaze_ts/generator/checkmv_<view>.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.pointmaze_ts.generator.maze_generator import DATA, DIRS, J, OUT, graphs, tag, test_mazes

N_STEPS = 64                        # codes per walk; tokens per walk = 2 * N_STEPS - 1


def side_table(g):
    """(cells, 4): index of the neighbour in each direction, or -1 for a wall"""
    ix = {p: i for i, p in enumerate(g.cells)}
    return np.array([[ix.get((x + dx, y + dy), -1) for dx, dy in DIRS] for x, y in g.cells])


def walk(g, nb, rng, n=N_STEPS):
    p, d = [int(rng.integers(len(g.cells)))], []
    for _ in range(n - 1):
        k = int(rng.integers(4)); q = nb[p[-1], k]; d.append(k); p.append(p[-1] if q < 0 else int(q))
    p = np.array(p); return g.codes[p, rng.integers(J, size=n)], np.array(d), p


def make_walks(G, per, seed):
    rng = np.random.default_rng(seed); C, D, P, M = [], [], [], []
    for m, g in enumerate(G):
        nb = side_table(g)
        for _ in range(per):
            c, d, p = walk(g, nb, rng); C.append(c); D.append(d); P.append(p); M.append(m)
    return np.array(C), np.array(D), np.array(P), np.array(M)


def tokens(C, D, K):
    """codes (N, n), moves (N, n-1) -> input (N, 2n-1) starting with START, target codes at the even outputs"""
    import torch
    N, n = C.shape; seq = torch.empty((N, 2 * n - 1), dtype=torch.long, device=C.device)
    seq[:, 0::2] = C; seq[:, 1::2] = K + D                                    # moves are tokens K..K+3
    return torch.cat([torch.full((N, 1), K + 4, dtype=torch.long, device=C.device), seq[:, :-1]], 1)   # START = K+4


def model(K, d=256, layers=4, heads=4, ctx=2 * N_STEPS):
    import torch
    import torch.nn as nn

    class Gen(nn.Module):
        def __init__(s):
            super().__init__()
            s.tok, s.pos = nn.Embedding(K + 5, d), nn.Embedding(ctx, d)
            s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True), layers)
            s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, K)

        def forward(s, x):
            T = x.shape[1]; m = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
            return s.head(s.ln(s.tr(s.tok(x) + s.pos(torch.arange(T, device=x.device)), mask=m, is_causal=True)))
    return Gen()


def code_logits(net, C, D, K):
    """log-probabilities of every code of the walk given everything before it (and the move that led to it): (N, n, K)"""
    import torch
    out = net(tokens(C, D, K)).float()[:, 0::2]
    return torch.log_softmax(out, -1)


def stage_train(a):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0); dv = torch.device("cuda")
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"]); G = graphs(cells, "train")
    Ctr, Dtr, _, _ = make_walks(G[:1900], a.walks, 0); Cdv, Ddv, _, _ = make_walks(G[1900:], 20, 1)
    print(f"walks: {len(Ctr)} train, {len(Cdv)} dev; moves into walls: {np.mean(Ctr[:, 1:] == Ctr[:, :-1]):.2f} of steps keep the code", flush=True)
    Ctr, Dtr, Cdv, Ddv = (torch.as_tensor(x, device=dv) for x in (Ctr, Dtr, Cdv, Ddv))
    net = model(K).to(dv); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    hist, best, t0 = [], (np.inf, None, 0), time.time()
    for s in range(1, a.steps + 1):
        b = torch.randint(len(Ctr), (a.batch,), device=dv)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.nll_loss(code_logits(net, Ctr[b], Dtr[b], K).flatten(0, 1), Ctr[b].flatten())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if s % 500 == 0 or s == a.steps:
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                dl = float(np.mean([F.nll_loss(code_logits(net, Cdv[i:i + 500], Ddv[i:i + 500], K).flatten(0, 1), Cdv[i:i + 500].flatten()).item() for i in range(0, len(Cdv), 500)]))
            net.train(); hist.append(dict(step=s, train=round(loss.item(), 4), dev=round(dl, 4)))
            if dl < best[0]:
                best = (dl, {k: v.detach().clone() for k, v in net.state_dict().items()}, s)
            print(f"  step {s}: train {loss.item():.3f}  dev mazes {dl:.3f}  {time.time() - t0:.0f} s", flush=True)
    print(f"kept step {best[2]} (dev {best[0]:.3f})", flush=True)
    torch.save(dict(model=best[1], step=best[2], K=K, hist=hist, args=vars(a)), DATA / f"genmv_{tag(a)}.pt")


def stage_check(a):
    import torch
    torch.manual_seed(0); dv = torch.device("cuda")
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"]); names, _ = test_mazes(a.family)
    Gtr, Gte = graphs(cells, "train"), graphs(cells, "test")
    sel = [i for i, n in enumerate(names) if n.startswith("rand")]
    net = model(K).to(dv); net.load_state_dict(torch.load(DATA / f"genmv_{tag(a)}.pt", map_location=dv)["model"]); net.eval()

    # counting baselines: P(next code | code, move) from the training walks, and the same counted inside this walk
    Ctr, Dtr, _, _ = make_walks(Gtr[:1900], 32, 0)
    uni = np.bincount(Ctr.ravel(), minlength=K) + 1.0; uni /= uni.sum()
    from collections import defaultdict
    bi = defaultdict(lambda: np.zeros(K))
    for c, d in zip(Ctr, Dtr):
        for t in range(len(d)):
            bi[(c[t], d[t])][c[t + 1]] += 1

    def bigram(c, d):
        v = bi.get((c, d)); return (uni * 0.01 + (v if v is not None else 0)) / (0.01 + (v.sum() if v is not None else 0))

    C, D, P, M = make_walks([Gte[i] for i in sel], a.test_walks, 7); NB = [side_table(Gte[i]) for i in sel]
    with torch.no_grad():
        lp = torch.cat([code_logits(net, torch.as_tensor(C[i:i + 200], device=dv), torch.as_tensor(D[i:i + 200], device=dv), K) for i in range(0, len(C), 200)]).cpu().numpy()

    rows = []
    for i in range(len(C)):
        g = Gte[sel[M[i]]]; nb = NB[M[i]]; seen, tried, walkc = {P[i, 0]}, set(), defaultdict(lambda: np.zeros(K))
        for t in range(N_STEPS):
            y = C[i, t]; pm = np.exp(lp[i, t])
            if t == 0:
                q = np.zeros(K); np.add.at(q, g.codes.ravel(), 1.0 / g.codes.size); b = ic = uni; kind = {}
            else:
                src, d = P[i, t - 1], D[i, t - 1]; dst = nb[src, d]; nxt = src if dst < 0 else dst
                q = np.zeros(K); np.add.at(q, g.codes[nxt], 1.0 / J)
                b = bigram(C[i, t - 1], d); w = walkc[(C[i, t - 1], d)]; ic = (w + b) / (w.sum() + 1)
                kind = dict(wall=bool(dst < 0), new=bool(nxt not in seen), side_tried=bool((src, d) in tried or (dst >= 0 and (dst, d ^ 1) in tried)),
                            p_stay=float(pm[C[i, t - 1]]))                    # the generator's belief that this push is a wall: the code it sees now comes again
                walkc[(C[i, t - 1], d)][y] += 1; tried.add((src, d)); seen.add(nxt)
            rows.append(dict(t=t, **kind, gen=-lp[i, t, y], oracle=-math.log(max(q[y], 1e-12)), in_walk=-math.log(ic[y]), bigram=-math.log(b[y]), unigram=-math.log(uni[y]),
                             gen_H=float(-(pm * lp[i, t]).sum()), oracle_H=float(-(q[q > 0] * np.log(q[q > 0])).sum()),
                             gen_top1=int(pm.argmax() == y), in_walk_top1=int(ic.argmax() == y), oracle_top1=int(q.argmax() == y)))
    R = {k: np.array([r.get(k, np.nan) for r in rows], float) for k in rows[1]}

    def m(q, k):
        return round(float(np.nanmean(R[k][q])), 4)
    on = R["t"] >= 1
    keys = ("gen", "oracle", "in_walk", "bigram", "unigram", "gen_top1", "in_walk_top1", "oracle_top1", "gen_H", "oracle_H")
    check1 = {f"t {lo}-{hi}": {k: m((R["t"] >= lo) & (R["t"] <= hi), k) for k in keys} for lo, hi in ((1, 3), (4, 15), (16, 63))}
    check1["all t >= 1"] = {k: m(on, k) for k in keys}
    epi = R["gen_H"] - R["oracle_H"]; exc = R["gen"] - R["oracle"]
    check2 = {int(t): dict(excess=round(float(exc[R["t"] == t].mean()), 4), epistemic=round(float(epi[R["t"] == t].mean()), 4)) for t in (1, 2, 4, 8, 16, 32, 48, 63)}
    groups = {"side never tried, next place new": on & (R["side_tried"] == 0) & (R["new"] == 1),
              "side never tried, wall": on & (R["side_tried"] == 0) & (R["wall"] == 1),
              "side never tried, place already seen": on & (R["side_tried"] == 0) & (R["new"] == 0) & (R["wall"] == 0),
              "side tried before": on & (R["side_tried"] == 1)}
    check3 = {k: dict(n=int(q.sum()), epistemic=round(float(epi[q].mean()), 4), excess=round(float(exc[q].mean()), 4), gen_top1=m(q, "gen_top1")) for k, q in groups.items()}

    # open or wall, for sides never tried (C5 panel 4): AUC of P(stay) for walls, accuracy at 0.5 (hops_picture, 4 Dec: 82 %)
    def wall_guess(q):
        y, s = R["wall"][q] == 1, R["p_stay"][q]; r = np.argsort(np.argsort(s)) + 1.0
        auc = (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1)
        return dict(n=int(q.sum()), share_walls=round(float(y.mean()), 3), auc=round(float(auc), 4), right_at_half=round(float(((s > 0.5) == y).mean()), 4),
                    right_by_always_open=round(float((~y).mean()), 4))
    untried = on & (R["side_tried"] == 0)
    check3["open or wall, sides never tried"] = wall_guess(untried)
    check3["open or wall, sides never tried, first 8 steps"] = wall_guess(untried & (R["t"] <= 8))
    check3["open or wall, sides tried before"] = wall_guess(on & (R["side_tried"] == 1))
    res = dict(view=a.view, K=K, mazes=len(sel), walks_per_maze=a.test_walks, codes_per_walk=N_STEPS, check1_predict=check1,
               check2_by_prompt_length=check2, check3_where=check3,
               note="nats per code. excess = generator loss minus oracle loss; epistemic = generator entropy minus oracle entropy "
                    "(the oracle knows the walls; its only uncertainty is which of the J renders is seen). Curiosity needs epistemic "
                    "high for sides never tried and low for sides tried before.")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"checkmv_{tag(a)}.json").write_text(json.dumps(res, indent=1))
    print("CHECK1", json.dumps(check1["all t >= 1"]), flush=True)
    print("CHECK2", json.dumps(check2), flush=True)
    print("CHECK3", json.dumps(check3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "check"])
    ap.add_argument("--view", default="raw")
    ap.add_argument("--family", default="random", choices=["random", "corridor"])
    ap.add_argument("--renders", default="centre", choices=["centre", "play"])
    ap.add_argument("--walks", type=int, default=32)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--test-walks", type=int, default=20)
    a = ap.parse_args()
    dict(train=stage_train, check=stage_check)[a.stage](a)
