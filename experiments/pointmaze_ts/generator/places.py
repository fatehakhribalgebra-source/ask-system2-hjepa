"""The maze generator with "go to place j" (7 Dec 2026, prompt_model_aif.html): no compass, no fixed pushes.

Walk:  place, try j, place reached, try j, place reached, ...   (all are codes of the shared codebook; "try j" has its own
       token per code). A try works if j can be reached by a short open path (at most 2 cells); otherwise the walker stays
       where it was, and the walk says so: i, try j, i. The generator learns two things from the same walks: which places
       are worth trying from here (the next "try" token: C5's candidates) and what a try leads to (the next place).

Training walks: from its cell the walker tries one of the free cells at most 2 steps away on the grid (uniformly), gets
there if the shortest open path is at most 2, else stays. Each place is seen as one of its J renders (cells_<tag>.npz).

The loop (explore): the generator proposes the M places it most expects to be tried next; for each, it predicts where the
try ends; the agent tries the one whose outcome it is least sure about (information gain one try ahead). H-JEPA (long_f05,
MPC on every imagined step, as play_world.steer) steers towards j's latent: the picture the agent itself saw when it was
at j in THIS maze, or, if j was never seen here, the code's exemplar from the training mazes (a guess). After `looks`
looks the code it sees is the outcome. True positions only mark coverage.

python experiments/pointmaze_ts/generator/places.py train [--renders play]
python experiments/pointmaze_ts/generator/places.py explore [--renders play] [--tries 40]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.pointmaze_ts.generator.maze_generator import DATA, DIRS, J, MID, OUT, graphs, tag, test_mazes

N_TRIES, REACH = 48, 2
lsuf = lambda a: "" if getattr(a, "n_tries", N_TRIES) == N_TRIES else f"_L{a.n_tries}"     # long-walk generators get their own file


def dist_table(g):
    """shortest open path (in cells) between every two free cells of one maze"""
    ix = {p: i for i, p in enumerate(g.cells)}; n = len(g.cells); Dm = np.full((n, n), 99, np.int64)
    for s in range(n):
        Dm[s, s] = 0; q = deque([s])
        while q:
            u = q.popleft(); x, y = g.cells[u]
            for dx, dy in DIRS:
                v = ix.get((x + dx, y + dy))
                if v is not None and Dm[s, v] > Dm[s, u] + 1:
                    Dm[s, v] = Dm[s, u] + 1; q.append(v)
    grid = np.abs(np.array(g.cells)[:, None] - np.array(g.cells)[None]).sum(-1)
    return Dm, grid


def walk(g, Dm, grid, rng, n=N_TRIES):
    p = int(rng.integers(len(g.cells))); seq = [g.codes[p, rng.integers(J)]]; cells = [p]
    for _ in range(n):
        cand = np.flatnonzero((grid[p] >= 1) & (grid[p] <= REACH))
        q = int(cand[rng.integers(len(cand))]); seq.append(-1 - g.codes[q, rng.integers(J)])      # try token, stored negative for now
        if Dm[p, q] <= REACH:
            p = q
        seq.append(g.codes[p, rng.integers(J)]); cells.append(p)
    return np.array(seq), np.array(cells)


def make_walks(G, per, seed, K, n=N_TRIES):
    rng = np.random.default_rng(seed); S = []
    for g in G:
        Dm, grid = dist_table(g)
        for _ in range(per):
            s, _c = walk(g, Dm, grid, rng, n); S.append(np.where(s < 0, K + (-1 - s), s))       # tries become tokens K..2K-1
    return np.array(S)


def model(K, d=256, layers=4, heads=4, ctx=2 * N_TRIES + 2):
    import torch
    import torch.nn as nn

    class Gen(nn.Module):
        def __init__(s):
            super().__init__()
            s.tok, s.pos = nn.Embedding(2 * K + 1, d), nn.Embedding(ctx, d)
            s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True), layers)
            s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, 2 * K)

        def forward(s, x):
            T = x.shape[1]; m = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
            return s.head(s.ln(s.tr(s.tok(x) + s.pos(torch.arange(T, device=x.device)), mask=m, is_causal=True)))
    return Gen()


def stage_train(a):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0); dv = torch.device("cuda")
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"]); G = graphs(cells, "train")
    Str = torch.as_tensor(make_walks(G[:1900], a.walks, 0, K, a.n_tries), device=dv); Sdv = torch.as_tensor(make_walks(G[1900:], 4, 1, K, a.n_tries), device=dv)
    st = lambda x: torch.cat([torch.full((len(x), 1), 2 * K, dtype=torch.long, device=dv), x[:, :-1]], 1)
    out_pos = torch.arange(Str.shape[1], device=dv) % 2 == 0                                   # even positions are places, odd are tries
    print(f"walks: {len(Str)} train, {len(Sdv)} dev, {Str.shape[1]} tokens each; tries that worked: {(Str[:, 2::2] == Str[:, 1::2] - K).float().mean().item():.2f} (code-exact)", flush=True)
    net = model(K, ctx=2 * a.n_tries + 2).to(dv); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    hist, best, t0 = [], (np.inf, None, 0), time.time()

    def losses(x):
        lg = net(st(x)).float(); ce = F.cross_entropy(lg.flatten(0, 1), x.flatten(), reduction="none").view(x.shape)
        return ce.mean(), ce[:, out_pos].mean(), ce[:, ~out_pos].mean()
    for s in range(1, a.steps + 1):
        b = torch.randint(len(Str), (a.batch,), device=dv)
        with torch.autocast("cuda", torch.bfloat16):
            loss = losses(Str[b])[0]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if s % 500 == 0 or s == a.steps:
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                L = np.mean([[v.item() for v in losses(Sdv[i:i + 100])] for i in range(0, len(Sdv), 100)], 0)
            net.train(); hist.append(dict(step=s, train=round(loss.item(), 4), dev=round(float(L[0]), 4), dev_places=round(float(L[1]), 4), dev_tries=round(float(L[2]), 4)))
            if L[0] < best[0]:
                best = (L[0], {k: v.detach().clone() for k, v in net.state_dict().items()}, s)
            print(f"  step {s}: train {loss.item():.3f}  dev {L[0]:.3f} (places {L[1]:.3f}, tries {L[2]:.3f})  {time.time() - t0:.0f} s", flush=True)
    print(f"kept step {best[2]} (dev {best[0]:.3f})", flush=True)
    torch.save(dict(model=best[1], step=best[2], K=K, n_tries=a.n_tries, hist=hist, args=vars(a)), DATA / f"genpl_{tag(a)}{lsuf(a)}.pt")


def stage_predict(a):
    """Does the GPT predict the maze? (user, 7 Dec: "if it predicts the maze that is enough".) Walks in the 40 unseen mazes,
    made like the training walks. Before each try (i, j) the GPT gives P(the try reaches j). Scored only on links the walk
    has never tried (i -> j or j -> i): that is predicting the unseen part of the maze. AUC (open vs blocked), and the same
    by how long the walk is. Baseline: counting the same link (place i, try j) in the training walks."""
    import torch
    torch.manual_seed(0); dv = torch.device("cuda")
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"]); names, _ = test_mazes(a.family)
    Gtr, Gte = graphs(cells, "train"), graphs(cells, "test"); sel = [i for i, nm in enumerate(names) if nm.startswith("rand")]
    net = model(K).to(dv); net.load_state_dict(torch.load(DATA / f"genpl_{tag(a)}.pt", map_location=dv)["model"]); net.eval()
    from collections import defaultdict
    cnt = defaultdict(lambda: [0, 0])
    for s in make_walks(Gtr[:1900], 32, 0, K):
        for t in range(1, len(s) - 1, 2):
            cnt[(int(s[t - 1]), int(s[t]) - K)][int(s[t + 1] == s[t] - K)] += 1
    rng = np.random.default_rng(7); rows = []
    for m in sel:
        g = Gte[m]; Dm, grid = dist_table(g)
        for _ in range(a.test_walks):
            seq, cl = walk(g, Dm, grid, rng); toks = np.where(seq < 0, K + (-1 - seq), seq)
            x = torch.as_tensor(np.r_[2 * K, toks[:-1]], device=dv)[None]
            with torch.no_grad():
                pr = torch.softmax(net(x).float()[0], -1).cpu().numpy()
            tried = set()
            for t in range(1, len(toks) - 1, 2):
                i_c, j_c = int(toks[t - 1]), int(toks[t]) - K                                   # place now, place tried (codes)
                link = (i_c, j_c); new = link not in tried and (j_c, i_c) not in tried           # as the agent sees it: by place codes
                opened = bool(cl[t // 2 + 1] != cl[t // 2])                                      # the truth: the walker moved
                p_gen = float(pr[t + 1, j_c] / pr[t + 1, :K].sum())                              # output t+1 predicts the place after "try j"
                c = cnt.get((i_c, j_c), [0, 0]); p_cnt = (c[1] + 0.5) / (sum(c) + 1)
                rows.append((t // 2, opened, new, p_gen, p_cnt)); tried.add(link)
    R = np.array(rows, dtype=float)

    def auc(y, s):
        y = y.astype(bool); r = np.argsort(np.argsort(s)) + 1.0
        return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / max(y.sum() * (~y).sum(), 1))
    res = dict(view=a.view, family=a.family, K=K, mazes=len(sel), walks_per_maze=a.test_walks)
    for name, q in (("links never tried", R[:, 2] == 1), ("links tried before", R[:, 2] == 0)):
        res[name] = dict(n=int(q.sum()), share_open=round(float(R[q, 1].mean()), 3), auc_generator=round(auc(R[q, 1], R[q, 3]), 4),
                         auc_counting=round(auc(R[q, 1], R[q, 4]), 4),
                         right_at_half_generator=round(float(((R[q, 3] > 0.5) == R[q, 1]).mean()), 4))
    res["never tried, by walk length"] = {f"{lo}-{hi}": round(auc(R[(R[:, 2] == 1) & (R[:, 0] >= lo) & (R[:, 0] <= hi), 1], R[(R[:, 2] == 1) & (R[:, 0] >= lo) & (R[:, 0] <= hi), 3]), 4)
                                         for lo, hi in ((0, 5), (6, 15), (16, 47))}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"predict_places_{tag(a)}.json").write_text(json.dumps(res, indent=1))
    print("PREDICT", json.dumps(res, indent=1), flush=True)


WHO = ("random", "untried", "curious", "curious_b")


def stage_explore(a):
    import torch
    from experiments.pointmaze_ts.many_mazes import Sim
    from experiments.pointmaze_ts.play_world import Body
    names, walls = test_mazes(a.family)
    sel = [i for i, nm in enumerate(names) if nm.startswith("rand")]; walls = [walls[i] for i in sel]
    rng = np.random.default_rng(0)
    starts = [(m, tuple(np.argwhere(~walls[m])[rng.integers((~walls[m]).sum())])) for m in range(len(walls)) for _ in range(a.starts)]
    agents = [(w, m, c) for w in WHO for m, c in starts]; n = len(agents)
    sim = Sim(); B = Body([walls[m] for _, m, _ in agents], [np.r_[np.array(c) + MID, 0.0, 0.0] for _, _, c in agents], sim)
    from experiments.pointmaze_ts.play_world import Jepa
    Jp = Jepa("long_f05"); dv = Jp.dv
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"])
    Cf, f2c = torch.as_tensor(cells["fine_centroids"], device=dv), torch.as_tensor(cells["fine_to_code"], device=dv)
    mean, proj = torch.as_tensor(cells["mean"], device=dv), torch.as_tensor(cells["proj"], device=dv)
    lat = np.load(DATA / f"latents_{a.wm}{tag(a)[len(a.view):]}.npz")["train_z"]; ex = cells["exemplar"]
    exemplar = torch.as_tensor(lat[np.maximum(ex, 0)].astype(np.float32), device=dv)            # the code's real latent from a training maze
    net = model(K).to(dv); net.load_state_dict(torch.load(DATA / f"genpl_{tag(a)}.pt", map_location=dv)["model"]); net.eval()

    def look():
        pics = B.pictures(range(n)); assert pics.std() > 5, "black frames"
        z = Jp.see(pics, B.x); v = Jp.vis(z); y = (v - mean) @ proj.T
        return z, v, f2c[((Cf ** 2).sum(1)[None] - 2 * y @ Cf.T).argmin(1)].cpu().numpy()

    def run(x):
        with torch.no_grad():
            return torch.softmax(net(torch.as_tensor(x, device=dv)).float()[:, -1], -1)

    cell = lambda: np.round(B.x[:, :2] - MID).astype(int)
    z, v, c0 = look(); seqs = [[2 * K, int(c)] for c in c0]; mem = [{int(c): v[i].clone()} for i, c in enumerate(c0)]
    seen_cells = [{tuple(c)} for c in cell()]; traj = [[tuple(c)] for c in cell()]
    curve = {w: [] for w in WHO}; ok_rate = {w: [] for w in WHO}; t0 = time.time()
    for t in range(a.tries):
        P = run(np.array(seqs))[:, K:]                                                      # which place to try next (try tokens)
        cur = np.array([s[-1] for s in seqs]); P[np.arange(n), cur] = 0
        cand = torch.topk(P, a.M, -1).indices.cpu().numpy()                                 # (n, M) proposed places
        x = np.concatenate([np.repeat(np.array(seqs), a.M, 0), (K + cand.reshape(-1))[:, None]], 1)
        Po = run(x)[:, :K].reshape(n, a.M, K); Po = Po / Po.sum(-1, keepdim=True)             # where each try ends
        H = -(Po * torch.log(Po + 1e-12)).sum(-1).cpu().numpy(); Po = Po.cpu().numpy()
        choice = np.empty(n, np.int64)
        for i, (w, _m, _c) in enumerate(agents):
            r = rng.random(a.M) * 1e-6; past = [(seqs[i][s], seqs[i][s + 1] - K, seqs[i][s + 2]) for s in range(1, len(seqs[i]) - 2, 2)]
            if w == "random":
                k = int(rng.integers(a.M))
            elif w == "untried":
                fresh = [k for k in range(a.M) if (cur[i], cand[i, k]) not in {(p_, j_) for p_, j_, _o in past}]
                k = fresh[int(rng.integers(len(fresh)))] if fresh else int(rng.integers(a.M))
            elif w == "curious":
                k = int(np.argmax(H[i] + r))
            else:
                Hb = np.empty(a.M)
                for kk in range(a.M):
                    q = a.w * Po[i, kk].copy()
                    for p_, j_, o_ in past:
                        if p_ == cur[i] and j_ == cand[i, kk]:
                            q[o_] += 1.0
                    q /= q.sum(); Hb[kk] = float(-(q[q > 0] * np.log(q[q > 0])).sum())
                k = int(np.argmax(Hb + r))
            choice[i] = cand[i, k]
        target = torch.stack([mem[i].get(int(choice[i]), exemplar[choice[i]]) for i in range(n)])
        memo = None
        for _ in range(a.looks):                                                            # H-JEPA steers to j's latent
            acts, memo = Jp.steer(z, target, memo, steps=a.opt_steps, mode="all")
            for i in range(n):
                B.step(i, acts[i])
            z, v, code = look()
        for i in range(n):
            seqs[i] += [K + int(choice[i]), int(code[i])]; mem[i].setdefault(int(code[i]), v[i].clone())
        for i, c in enumerate(cell()):
            seen_cells[i].add(tuple(c)); traj[i].append(tuple(c))
        for w in WHO:
            q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == w]
            curve[w].append(float(np.mean([len(seen_cells[i]) / (~walls[agents[i][1]]).sum() for i in q])))
            ok_rate[w].append(float(np.mean([code[i] == choice[i] for i in q])))
        if (t + 1) % 5 == 0:
            print(f"  try {t + 1}: " + "  ".join(f"{w} {curve[w][-1]:.3f}" for w in WHO) + f"  {time.time() - t0:.0f} s", flush=True)
    cpc = {}
    for w in WHO:
        q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == w]; vals = []
        for i in q:
            per = {}
            for s, c in zip(traj[i], seqs[i][1::2]):
                per.setdefault(s, set()).add(int(c))
            vals.append(np.mean([len(x) for x in per.values()]))
        cpc[w] = round(float(np.mean(vals)), 3)
    marks = [m for m in (10, 20, 40) if m <= a.tries]
    res = dict(view=a.view, family=a.family, renders=a.renders, mazes=len(walls), starts_per_maze=a.starts, tries=a.tries, looks_per_try=a.looks,
               env_steps_per_try=5 * a.looks, candidates=a.M, coverage={w: {str(m): round(curve[w][m - 1], 4) for m in marks} for w in WHO},
               reached_the_place_tried={w: round(float(np.mean(ok_rate[w])), 3) for w in WHO}, codes_per_real_cell=cpc, curve=curve)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"explore_places_{tag(a)}.json").write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps(res["coverage"]), "\nREACHED", json.dumps(res["reached_the_place_tried"]), "\nCODES PER CELL", json.dumps(cpc), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "explore", "predict"])
    ap.add_argument("--test-walks", type=int, default=20)
    ap.add_argument("--n-tries", type=int, default=N_TRIES, help="tries per training walk (7 Dec: 220 for long walks)")
    ap.add_argument("--view", default="raw")
    ap.add_argument("--family", default="random", choices=["random", "corridor"])
    ap.add_argument("--renders", default="centre", choices=["centre", "play"])
    ap.add_argument("--wm", default="long_f05")
    ap.add_argument("--walks", type=int, default=32)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tries", type=int, default=40)
    ap.add_argument("--looks", type=int, default=6, help="looks per try; one look = 5 env steps")
    ap.add_argument("--opt-steps", type=int, default=30)
    ap.add_argument("--M", type=int, default=6, help="places the generator proposes per tick")
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--w", type=float, default=1.0)
    a = ap.parse_args()
    dict(train=stage_train, explore=stage_explore, predict=stage_predict)[a.stage](a)
