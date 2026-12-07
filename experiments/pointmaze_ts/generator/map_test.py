"""Does the generator write the right map from the agent's few real steps? (user, 7 Dec)

The agent takes real steps in an unseen maze (place codes = System 2's places, "try j" steered by H-JEPA, as
explore_aif.py). Who chooses the next try:
  certain   the try that most raises the generator's certainty about the walks it writes: the largest disagreement
            between K imagined walks about where the try ends (Info = mutual information, explore_aif.py part 1), so
            seeing the real outcome removes the most disagreement
  random    any of the M places the generator proposes
  untried   a proposed try not yet made from here
After `--checks` real steps the generator writes N walks of T tries from the agent's real walk. Each imagined try
"i -> j" is a link it claims: open if the walk reached j, blocked if it stayed at i. Imagined map: P(open | i, j) =
share of its imagined tries of i -> j that reached j.

True map (only for scoring): place codes i, j of this maze are linked if some cell of i and some cell of j are joined by
an open path of at most 2 cells (the rule of the training walks); a pair counts only if two such cells are at most 2
apart on the grid (the walker never tries further). Scored: AUC (open vs blocked) of the imagined map over the links it
wrote, the share of true open links it wrote as open (recall) and the share of its open links that are true
(precision), all links and only links that touch a place the agent has not been to yet (the unseen part). Certainty:
mean entropy of P(open) over the links it wrote (lower = the N walks agree more).

python experiments/pointmaze_ts/generator/map_test.py --view places
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

from experiments.pointmaze_ts.generator.maze_generator import DATA, MID, OUT, graphs, tag, test_mazes
from experiments.pointmaze_ts.generator.places import REACH, dist_table, model

WHO = ("random", "untried", "certain")


def true_links(g, Dm, grid):
    """{(i, j): open?} over the place codes of one maze"""
    place_cells = {}
    for c in range(len(g.cells)):
        for code in set(g.codes[c].tolist()):
            place_cells.setdefault(int(code), []).append(c)
    out = {}
    for i, ci in place_cells.items():
        for j, cj in place_cells.items():
            if i == j:
                continue
            near = [(a, b) for a in ci for b in cj if grid[a, b] <= REACH]
            if near:
                out[(i, j)] = any(Dm[a, b] <= REACH for a, b in near)
    return out, place_cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="places")
    ap.add_argument("--family", default="random", choices=["random", "corridor"])
    ap.add_argument("--renders", default="centre")
    ap.add_argument("--wm", default="long_f05")
    ap.add_argument("--tries", type=int, default=20)
    ap.add_argument("--checks", default="5,10,20")
    ap.add_argument("--looks", type=int, default=6)
    ap.add_argument("--opt-steps", type=int, default=30)
    ap.add_argument("--M", type=int, default=6)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--H", type=int, default=4)
    ap.add_argument("--N", type=int, default=16, help="imagined walks written for the map")
    ap.add_argument("--T", type=int, default=24, help="tries per imagined walk")
    ap.add_argument("--starts", type=int, default=3)
    a = ap.parse_args(); checks = [int(x) for x in a.checks.split(",")]
    import torch
    from experiments.pointmaze_ts.many_mazes import Sim
    from experiments.pointmaze_ts.play_world import Body
    names, walls = test_mazes(a.family); sel = [i for i, nm in enumerate(names) if nm.startswith("rand")]
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"]); Gte = graphs(cells, "test")
    walls = [walls[i] for i in sel]; Gm = [Gte[i] for i in sel]; TL = [true_links(g, *dist_table(g)) for g in Gm]
    rng = np.random.default_rng(0)
    starts = [(m, tuple(np.argwhere(~walls[m])[rng.integers((~walls[m]).sum())])) for m in range(len(walls)) for _ in range(a.starts)]
    agents = [(w, m, c) for w in WHO for m, c in starts]; n = len(agents)
    sim = Sim(); B = Body([walls[m] for _, m, _ in agents], [np.r_[np.array(c) + MID, 0.0, 0.0] for _, _, c in agents], sim)
    from experiments.pointmaze_ts.play_world import Jepa
    Jp = Jepa(a.wm); dv = Jp.dv
    Cf, f2c = torch.as_tensor(cells["fine_centroids"], device=dv), torch.as_tensor(cells["fine_to_code"], device=dv)
    mean, proj = torch.as_tensor(cells["mean"], device=dv), torch.as_tensor(cells["proj"], device=dv)
    lat = np.load(DATA / f"latents_{a.wm}{tag(a)[len(a.view):]}.npz")["train_z"]
    exemplar = torch.as_tensor(lat[np.maximum(cells["exemplar"], 0)].astype(np.float32), device=dv)
    sqC = (Cf ** 2).sum(1)
    net = model(K).to(dv); net.load_state_dict(torch.load(DATA / f"genpl_{tag(a)}.pt", map_location=dv)["model"]); net.eval(); S0 = 2 * K

    def look():
        pics = B.pictures(range(n)); assert pics.std() > 5, "black frames"
        z = Jp.see(pics, B.x); v = Jp.vis(z); y = (v - mean) @ proj.T
        return z, v, f2c[(sqC[None] - 2 * y @ Cf.T).argmin(1)].cpu().numpy()

    def logits(x, chunk=4096):
        with torch.no_grad():
            return torch.cat([net(x[i:i + chunk]).float()[:, -1] for i in range(0, len(x), chunk)])

    def write(x, tries):
        """continue each sequence by `tries` imagined tries: (try j, place reached)"""
        for _ in range(tries):
            tr = torch.multinomial(torch.softmax(logits(x)[:, K:], -1), 1) + K; x = torch.cat([x, tr], 1)
            o = torch.multinomial(torch.softmax(logits(x)[:, :K], -1), 1); x = torch.cat([x, o], 1)
        return x

    def score(i, seq):
        """imagined map from N walks written after the real walk seq, against the true map of agent i's maze"""
        tl, place_cells = TL[agents[i][1]]; visited = set(seq[1::2])
        x = write(torch.as_tensor(np.array([seq] * a.N), device=dv), a.T).cpu().numpy()[:, len(seq):]
        claim = {}
        for row in x:
            prev = seq[-1]
            for s in range(0, len(row), 2):
                j, o = int(row[s]) - K, int(row[s + 1])
                c = claim.setdefault((prev, j), [0, 0]); c[0] += 1; c[1] += int(o == j); prev = o
        out = {}
        for part, keep in (("all", lambda l: True), ("unseen", lambda l: l[0] not in visited or l[1] not in visited)):
            L = [(l, c[1] / c[0]) for l, c in claim.items() if l in tl and keep(l)]
            y = np.array([tl[l] for l, _ in L], bool); p = np.array([q for _, q in L])
            true_open = [l for l, v in tl.items() if v and keep(l)]
            said_open = {l for l, q in L if q >= 0.5}
            out[part] = dict(n=len(L), y=y, p=p, recall=len(said_open & set(true_open)) / max(len(true_open), 1),
                             precision=float(np.mean([tl[l] for l in said_open])) if said_open else np.nan,
                             H=float(np.mean([-(q * np.log(q + 1e-9) + (1 - q) * np.log(1 - q + 1e-9)) for _, q in L])) if L else np.nan)
        return out

    def auc(y, s):
        if y.all() or (~y).all():
            return np.nan
        r = np.argsort(np.argsort(s)) + 1.0
        return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))

    z, v, cur = look(); seqs = [[S0, int(c)] for c in cur]; mem = [{int(c): v[i].clone()} for i, c in enumerate(cur)]
    res = {w: {} for w in WHO}; t0 = time.time()
    for t in range(1, a.tries + 1):
        lg = logits(torch.as_tensor(np.array(seqs), device=dv)); pt = torch.softmax(lg[:, K:], -1); pt[torch.arange(n), torch.as_tensor(cur, device=dv)] = 0
        cand = torch.topk(pt, a.M, -1).indices.cpu().numpy()
        C_ = [i for i in range(n) if agents[i][0] == "certain"]; Info = np.zeros((n, a.M))
        x = torch.as_tensor(np.array([seqs[i] for i in C_]), device=dv).repeat_interleave(a.K, 0)
        x = write(x, a.H); back = torch.as_tensor(np.repeat(cur[C_], a.K), device=dv)[:, None]; x = torch.cat([x, back + K, back], 1)
        cj = torch.as_tensor(np.repeat(cand[C_], a.K, 0), device=dv)
        pk = torch.softmax(logits(torch.cat([x.repeat_interleave(a.M, 0), (cj.reshape(-1) + K)[:, None]], 1))[:, :K], -1).reshape(len(C_), a.K, a.M, K)
        pm = pk.mean(1); Info[C_] = ((-(pm * torch.log(pm + 1e-12)).sum(-1)) - (-(pk * torch.log(pk + 1e-12)).sum(-1)).mean(1)).cpu().numpy()
        choice = np.empty(n, np.int64)
        for i, (w, _m, _c) in enumerate(agents):
            if w == "random":
                choice[i] = cand[i, rng.integers(a.M)]
            elif w == "untried":
                done = {(seqs[i][s], seqs[i][s + 1] - K) for s in range(1, len(seqs[i]) - 1, 2)}
                fresh = [j for j in cand[i] if (cur[i], j) not in done]; choice[i] = fresh[rng.integers(len(fresh))] if fresh else cand[i, rng.integers(a.M)]
            else:
                choice[i] = cand[i, int(np.argmax(Info[i] + rng.random(a.M) * 1e-6))]
        target = torch.stack([mem[i].get(int(choice[i]), exemplar[choice[i]]) for i in range(n)]); memo = None
        for _ in range(a.looks):
            acts, memo = Jp.steer(z, target, memo, steps=a.opt_steps, mode="all")
            for i in range(n):
                B.step(i, acts[i])
            z, v, code = look()
        for i in range(n):
            seqs[i] += [K + int(choice[i]), int(code[i])]; mem[i].setdefault(int(code[i]), v[i].clone())
        cur = code
        if t in checks:
            for w in WHO:
                q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == w]; S = [score(i, seqs[i]) for i in q]; r = {}
                for part in ("all", "unseen"):
                    y = np.concatenate([s[part]["y"] for s in S]); p = np.concatenate([s[part]["p"] for s in S])
                    r[part] = dict(links=int(len(y)), share_open=round(float(y.mean()), 3) if len(y) else None, auc=round(auc(y, p), 4),
                                   recall=round(float(np.nanmean([s[part]["recall"] for s in S])), 4),
                                   precision=round(float(np.nanmean([s[part]["precision"] for s in S])), 4),
                                   uncertainty=round(float(np.nanmean([s[part]["H"] for s in S])), 4))
                res[w][t] = r
            print(f"after {t} real steps ({time.time() - t0:.0f} s):", flush=True)
            for w in WHO:
                print(f"  {w:8s} all {json.dumps(res[w][t]['all'])}\n  {'':8s} unseen {json.dumps(res[w][t]['unseen'])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"map_test_{tag(a)}.json").write_text(json.dumps(dict(args=vars(a), mazes=len(walls), result=res), indent=1))


if __name__ == "__main__":
    main()
