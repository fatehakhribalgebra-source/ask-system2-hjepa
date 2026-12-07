"""The place generator inside active inference (7 Dec 2026): the five parts the user's prompt-model drawing and Friston et
al. 2512.21129 ask for, on top of places.py (same generator genpl_<tag>.pt, same mazes, starts and H-JEPA steering).

  1 K imagined walks -> information gain about the maze. The GPT completes the walk K times (each completion = one
    imagined maze m_k). To ask m_k "from here, where does a try at j end?", the imagined walk is brought back here (a
    try of the present place that reaches it) and then asked: p_k(o | j). Info(j) = H[mean_k p_k] - mean_k H[p_k] = the
    mutual information between the maze and the outcome. What every imagined maze agrees is noise (e.g. which of a
    place's renders is seen) counts for nothing.
  2 Novelty: real Dirichlet counts of where each try (place i, try j) has really ended, over 3 outcomes (reached j /
    stayed at i / elsewhere); the generator's prediction is worth w tries. Novelty(j) = sum_o q(o) (1/a_o - 1/a_0) / 2,
    as place_graph.novelty: about (outcomes - 1) / (2 (w + tries)), large for links tried few times.
  3 Soft A + Bayes filter: q(place | latent) from the distance to the fine centroids (summed within each code), times
    the prediction of where the try would end (the transition prior). The prompt gets the most probable place.
  4 Choice: P(j) = softmax(ln E(j) - gamma G(j)), G(j) = risk(j) - Info(j) - Novelty(j); E = the GPT's own proposal of
    what to try (habits); risk = -E_q(o|j)[ln C(o)] with C the preferred codes (flat when only exploring, so risk is the
    same for every j). One try ahead, no search.
  5 Occam's razor per link: hypotheses "the try (i, j) always reaches j" and "always stays at i" against the full
    model, by Bayesian model reduction of the real counts (Dirichlet(1,1,1) over reached j / stayed / elsewhere). When
    one wins by --razor nats the link is settled: its counts are multiplied by 512 (Friston et al.) and it offers no
    information or novelty any more. Friston et al. use 16 nats; with a few tries per link that is never reached, so the
    default here is 3 (about 5 consistent tries). Said so in the results.

python experiments/pointmaze_ts/generator/explore_aif.py [--renders play] [--K 8] [--H 4] [--gamma 8] [--razor 3]
-> results/pointmaze_ts/generator/explore_aif_<tag>.json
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
from scipy.special import gammaln

from experiments.pointmaze_ts.generator.maze_generator import DATA, MID, OUT, tag, test_mazes
from experiments.pointmaze_ts.generator.places import model

WHO = ("random", "untried", "aif")


def razor_log_odds(n_reach, n_stay, n_else):
    """ln P(data | always reach) or ln P(data | always stay), whichever is larger, minus ln P(data | Dirichlet(1,1,1))"""
    n = n_reach + n_stay + n_else
    full = gammaln(3) - gammaln(3 + n) + gammaln(1 + n_reach) + gammaln(1 + n_stay) + gammaln(1 + n_else)
    reduced = 0.0 if (n_stay + n_else == 0 or n_reach + n_else == 0) and n > 0 else -np.inf
    return reduced - full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="raw")
    ap.add_argument("--family", default="random", choices=["random", "corridor"])
    ap.add_argument("--renders", default="play", choices=["centre", "play"])
    ap.add_argument("--wm", default="long_f05")
    ap.add_argument("--tries", type=int, default=40)
    ap.add_argument("--looks", type=int, default=6)
    ap.add_argument("--opt-steps", type=int, default=30)
    ap.add_argument("--M", type=int, default=6, help="places the GPT proposes per tick")
    ap.add_argument("--K", type=int, default=8, help="imagined walks (mazes) per tick")
    ap.add_argument("--H", type=int, default=4, help="tries in each imagined walk")
    ap.add_argument("--w", type=float, default=1.0, help="the generator's prediction is worth w real tries")
    ap.add_argument("--gamma", type=float, default=8.0)
    ap.add_argument("--razor", type=float, default=3.0)
    ap.add_argument("--starts", type=int, default=3)
    a = ap.parse_args()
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
    Jp = Jepa(a.wm); dv = Jp.dv
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"])
    Cf, f2c = torch.as_tensor(cells["fine_centroids"], device=dv), torch.as_tensor(cells["fine_to_code"], device=dv)
    mean, proj = torch.as_tensor(cells["mean"], device=dv), torch.as_tensor(cells["proj"], device=dv)
    lat = np.load(DATA / f"latents_{a.wm}{tag(a)[len(a.view):]}.npz")["train_z"]
    exemplar = torch.as_tensor(lat[np.maximum(cells["exemplar"], 0)].astype(np.float32), device=dv)
    Y = (torch.as_tensor(lat[np.random.default_rng(1).choice(len(lat), 20000, replace=False)].astype(np.float32), device=dv) - mean) @ proj.T
    sqC = (Cf ** 2).sum(1)
    tau = float(((Y ** 2).sum(1)[:, None] + sqC[None] - 2 * Y @ Cf.T).min(1).values.mean())      # 3: the width of A, from the data
    net = model(K).to(dv); net.load_state_dict(torch.load(DATA / f"genpl_{tag(a)}.pt", map_location=dv)["model"]); net.eval()
    S0 = 2 * K

    def look():
        pics = B.pictures(range(n)); assert pics.std() > 5, "black frames"
        z = Jp.see(pics, B.x); v = Jp.vis(z); y = (v - mean) @ proj.T
        d2 = (y ** 2).sum(1)[:, None] + sqC[None] - 2 * y @ Cf.T
        qf = torch.softmax(-(d2 - d2.min(1, keepdim=True).values) / tau, 1)
        qA = torch.zeros(n, K, device=dv).index_add_(1, f2c, qf)                              # 3: soft A, q(place | latent)
        return z, v, qA

    def logits(x, chunk=4096):
        out = []
        with torch.no_grad():
            for i in range(0, len(x), chunk):
                out.append(net(x[i:i + chunk]).float()[:, -1])
        return torch.cat(out)

    def pad(seqs):
        L = max(len(s) for s in seqs); return torch.as_tensor(np.array([[S0] * (L - len(s)) + s for s in seqs]), device=dv)

    cell = lambda: np.round(B.x[:, :2] - MID).astype(int)
    z, v, qA = look(); cur = qA.argmax(1).cpu().numpy()
    seqs = [[S0, int(c)] for c in cur]; mem = [{int(c): v[i].clone()} for i, c in enumerate(cur)]
    counts = [dict() for _ in range(n)]                                                         # 2: (i, j) -> {outcome: count}
    settled = [dict() for _ in range(n)]                                                        # 5: (i, j) -> settled outcome
    seen_cells = [{tuple(c)} for c in cell()]; traj = [[tuple(c)] for c in cell()]
    curve = {w: [] for w in WHO}; ok = {w: [] for w in WHO}; trace = dict(info=[], novelty=[], settled_links=[], stopped=[])
    stopped = np.zeros(n, bool); t0 = time.time()
    for t in range(a.tries):
        # proposals: the GPT's own next try (E), M places other than the present one
        lg = logits(pad(seqs)); pt = torch.softmax(lg[:, K:], -1); pt[torch.arange(n), torch.as_tensor(cur, device=dv)] = 0
        cand = torch.topk(pt, a.M, -1).indices.cpu().numpy(); E = np.take_along_axis(pt.cpu().numpy(), cand, 1); E = E / E.sum(1, keepdims=True)

        # 1: K imagined walks per agent (only the aif agents need them)
        A_ = [i for i in range(n) if agents[i][0] == "aif" and not stopped[i]]
        Info = np.zeros((n, a.M)); Pmix = np.zeros((n, a.M, K))
        if A_:
            x = pad([seqs[i] for i in A_]).repeat_interleave(a.K, 0)
            for h in range(a.H):
                p = torch.softmax(logits(x)[:, K:], -1); tr = torch.multinomial(p, 1) + K; x = torch.cat([x, tr], 1)
                p = torch.softmax(logits(x)[:, :K], -1); o = torch.multinomial(p, 1); x = torch.cat([x, o], 1)
            back = torch.as_tensor(np.repeat(cur[A_], a.K), device=dv)[:, None]
            x = torch.cat([x, back + K, back], 1)                                               # the imagined walk comes back here
            cj = torch.as_tensor(np.repeat(cand[A_], a.K, 0), device=dv)                        # (len(A_)*K, M)
            xq = torch.cat([x.repeat_interleave(a.M, 0), (cj.reshape(-1) + K)[:, None]], 1)
            pk = torch.softmax(logits(xq)[:, :K], -1).reshape(len(A_), a.K, a.M, K)          # p_k(o | try j)
            pm = pk.mean(1); Hm = -(pm * torch.log(pm + 1e-12)).sum(-1); Hk = -(pk * torch.log(pk + 1e-12)).sum(-1).mean(1)
            Info[A_] = (Hm - Hk).cpu().numpy(); Pmix[A_] = pm.cpu().numpy()

        choice = np.empty(n, np.int64); infos, novs = [], []
        for i, (w, _m, _c) in enumerate(agents):
            if w == "random":
                choice[i] = cand[i, rng.integers(a.M)]; continue
            if w == "untried":
                fresh = [j for j in cand[i] if (cur[i], j) not in counts[i]]
                choice[i] = fresh[rng.integers(len(fresh))] if fresh else cand[i, rng.integers(a.M)]; continue
            if stopped[i]:
                choice[i] = cur[i]; continue
            G = np.empty(a.M); nov = np.empty(a.M); inf = Info[i].copy()
            for k, j in enumerate(cand[i]):
                key = (int(cur[i]), int(j))
                if key in settled[i]:
                    inf[k] = 0.0; nov[k] = 0.0; G[k] = 0.0; continue
                # 2: novelty over 3 outcomes of the link (reached j / stayed / elsewhere): prior = the generator's
                # prediction worth w tries, plus the real counts. With thousands of codes the sum blew up (7 Dec, ~600 nats).
                pm_ = Pmix[i, k]; prior3 = np.array([pm_[j], pm_[cur[i]], max(1.0 - pm_[j] - pm_[cur[i]], 0.0)]) + 1e-3
                q = a.w * prior3 / prior3.sum(); c_ = counts[i].get(key, {})
                q += np.array([c_.get(int(j), 0), c_.get(int(cur[i]), 0), sum(c_.values()) - c_.get(int(j), 0) - c_.get(int(cur[i]), 0)])
                a0 = q.sum(); nov[k] = float(((q / a0) * 0.5 * (1 / q - 1 / a0)).sum())
                G[k] = 0.0 - inf[k] - nov[k]                                                     # 4: risk is flat while exploring
            lp = np.log(E[i] + 1e-12) - a.gamma * G; pr = np.exp(lp - lp.max()); pr /= pr.sum()
            if (inf + nov).max() < 1e-3:                                                         # nothing left to learn here: stop
                stopped[i] = True; choice[i] = cur[i]; continue
            k = int(rng.choice(a.M, p=pr)); choice[i] = cand[i, k]; infos.append(inf[k]); novs.append(nov[k])

        target = torch.stack([mem[i].get(int(choice[i]), exemplar[choice[i]]) for i in range(n)])
        memo = None
        for _ in range(a.looks):
            acts, memo = Jp.steer(z, target, memo, steps=a.opt_steps, mode="all")
            for i in range(n):
                if not (stopped[i] and choice[i] == cur[i]):
                    B.step(i, acts[i])
            z, v, qA = look()
        # 3: Bayes filter: q(place) ~ prediction of where the try ends x soft A
        prior = torch.full((n, K), 1.0 / K, device=dv)
        if A_:
            idx = [int(np.flatnonzero(cand[i] == choice[i])[0]) if choice[i] in cand[i] else -1 for i in A_]
            for r, (i, k) in enumerate(zip(A_, idx)):
                if k >= 0:
                    prior[i] = 0.5 * torch.as_tensor(Pmix[i, k], device=dv) + 0.5 / K
        post = qA * prior; post = post / post.sum(1, keepdim=True); new = post.argmax(1).cpu().numpy()
        for i in range(n):
            key = (int(cur[i]), int(choice[i])); counts[i].setdefault(key, {}); counts[i][key][int(new[i])] = counts[i][key].get(int(new[i]), 0) + 1
            c_ = counts[i][key]; nr, ns = c_.get(int(choice[i]), 0), c_.get(int(cur[i]), 0); ne = sum(c_.values()) - nr - ns
            if agents[i][0] == "aif" and key not in settled[i] and razor_log_odds(nr, ns, ne) > a.razor:   # 5: Occam's razor
                settled[i][key] = int(choice[i]) if nr >= ns else int(cur[i]); counts[i][key] = {o_: 512 * c for o_, c in c_.items()}
            seqs[i] += [K + int(choice[i]), int(new[i])]; mem[i].setdefault(int(new[i]), v[i].clone())
        prev = cur; cur = new
        for i, c in enumerate(cell()):
            seen_cells[i].add(tuple(c)); traj[i].append(tuple(c))
        for w in WHO:
            q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == w]
            curve[w].append(float(np.mean([len(seen_cells[i]) / (~walls[agents[i][1]]).sum() for i in q])))
            ok[w].append(float(np.mean([new[i] == choice[i] for i in q])))
        trace["info"].append(float(np.mean(infos)) if infos else 0.0); trace["novelty"].append(float(np.mean(novs)) if novs else 0.0)
        trace["settled_links"].append(float(np.mean([len(settled[i]) for i in range(n) if agents[i][0] == "aif"])))
        trace["stopped"].append(float(np.mean([stopped[i] for i in range(n) if agents[i][0] == "aif"])))
        if (t + 1) % 5 == 0:
            print(f"  try {t + 1}: " + "  ".join(f"{w} {curve[w][-1]:.3f}" for w in WHO) +
                  f"  | info {trace['info'][-1]:.3f} novelty {trace['novelty'][-1]:.3f} settled {trace['settled_links'][-1]:.1f} stopped {trace['stopped'][-1]:.2f}  {time.time() - t0:.0f} s", flush=True)
    cpc = {}
    for w in WHO:
        vals = []
        for i in [i for i, (ww, _m, _c) in enumerate(agents) if ww == w]:
            per = {}
            for s_, c_ in zip(traj[i], seqs[i][1::2]):
                per.setdefault(s_, set()).add(int(c_))
            vals.append(np.mean([len(x) for x in per.values()]))
        cpc[w] = round(float(np.mean(vals)), 3)
    marks = [m for m in (10, 20, 40) if m <= a.tries]
    res = dict(args=vars(a), mazes=len(walls), coverage={w: {str(m): round(curve[w][m - 1], 4) for m in marks} for w in WHO},
               reached_the_place_tried={w: round(float(np.mean(ok[w])), 3) for w in WHO}, codes_per_real_cell=cpc,
               aif_trace={k: [round(x, 4) for x in v_] for k, v_ in trace.items()}, curve=curve,
               note="aif = K imagined walks (info about the maze) + novelty + soft A with Bayes filter + softmax(ln E - gamma G) + Occam's razor per link")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"explore_aif_{tag(a)}.json").write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps(res["coverage"]), "\nREACHED", json.dumps(res["reached_the_place_tried"]), "\nCODES PER CELL", json.dumps(cpc), flush=True)


if __name__ == "__main__":
    main()
