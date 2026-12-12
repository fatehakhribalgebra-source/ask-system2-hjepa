# Copied from experiments/pointmaze_ts/explore_jepa.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Stage 4b: exploring for real (4 Dec 2026). The many-maze JEPA sees and steers, level 2 guesses what the sides do, the map is made of remembered pictures
(ask/system2/play_map.py). 40 random mazes never trained on, one life of --plays x 60 model steps (300 env steps) each, no reset between plays.
Positions and walls only mark the result: share of the free cells visited; places per visited cell; share of lived connections that join neighbouring cells.
python experiments/pointmaze_ts/explore_jepa.py --who curious guess nearest random [--plays 2] -> results/pointmaze_ts/explore/real<tag>.json, maps in .npz
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from experiments.pointmaze_ts.dream_maps import DATA
from experiments.pointmaze_ts.many_mazes import Sim
from experiments.pointmaze_ts.play_world import DIRS, MID, ROOT, Body, Jepa
from ask.system2.hop_level import HopLevel
from ask.system2.play_map import PlayMap

O = ROOT / "results" / "pointmaze_ts" / "explore"


class Guess:
    """level 2 on top of level 1's dream of a hop"""

    def __init__(self, N, name="hops"):
        st = torch.load(ROOT / "checkpoints" / "ts_many" / f"{name}.pt", map_location="cpu", weights_only=False); self.m = HopLevel(**st["args"]); self.m.load_state_dict({k: v.float() for k, v in st["model"].items()}); self.m.to(N.dv).eval().requires_grad_(False); self.N, self.learned, self.H = N, st["learned"], N.hop(DIRS)

    @torch.no_grad()
    def all(self, tok):
        """tokens (n, 1, 1, dim) -> P(open) (n, 4), landings (n, 4, 384)"""
        n = len(tok); d = self.N.roll(tok[:, None].expand(-1, 4, -1, -1, -1).flatten(0, 1), self.H[None].expand(n, -1, -1, -1).flatten(0, 1))[0][:, [1, 3]]; z = self.N.vis(tok)[:, None].expand(-1, 4, -1).flatten(0, 1); s = torch.arange(4, device=tok.device).repeat(n); g, l = self.m(z, s, d)
        return torch.sigmoid(g).unflatten(0, (n, 4)).cpu().numpy(), l.unflatten(0, (n, 4)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--who", nargs="+", default=["curious", "guess", "nearest", "random"]); ap.add_argument("--plays", type=int, default=2); ap.add_argument("--mazes", type=int, default=40); ap.add_argument("--opt-steps", type=int, default=30); ap.add_argument("--level2", default="hops"); ap.add_argument("--same", type=float, default=0.45); ap.add_argument("--hop-cost", type=float, default=0.1, help="efe: nats per hop; also --who efe:0.05"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default=""); a = ap.parse_args()
    te = np.load(DATA / "test.npz"); ti = [i for i, n in enumerate(te["names"]) if str(n).startswith("rand")][: a.mazes]; rng = np.random.default_rng(a.seed); starts = []
    for i in ti:
        F = np.argwhere(~te["walls"][i]); starts.append(np.r_[F[rng.integers(len(F))] + MID, 0, 0])
    J = [(w, m) for w in a.who for m in range(len(ti))]; n = len(J); B = Body([te["walls"][ti[m]] for _w, m in J], [starts[m] for _w, m in J], Sim()); N = Jepa(); G = Guess(N, a.level2); A = [PlayMap(G.learned["usual_hop"], who=w.split(":")[0], same=a.same, hop_cost=float(w.split(":")[1]) if ":" in w else a.hop_cost, seed=1000 * a.seed + m) for w, m in J]; T = 60 * a.plays; t0 = time.time()
    seen = [{tuple(np.round(B.x[k, :2] - MID).astype(int))} for k in range(n)]; free = np.array([(~B.w[k]).sum() for k in range(n)]); cov, places = np.zeros((n, T)), np.zeros((n, T), int); stop = np.full(n, -1); at = [[] for _ in range(n)]; path = np.full((n, T + 1, 2), np.nan, np.float32); path[:, 0] = B.x[:, :2]; memo, tgt = None, None
    for t in range(T):
        live = np.flatnonzero(stop < 0)
        if not len(live):
            cov[:, t:], places[:, t:] = cov[:, [t - 1]], places[:, [t - 1]]; break
        tok = N.see(B.pictures(live), B.x[live]); z = N.vis(tok).cpu().numpy(); P, L = G.all(tok); go, new = [], np.zeros((n, 384), np.float32) if tgt is None else tgt.copy(); fresh = np.zeros(n, bool)
        for b, k in enumerate(live):
            m = len(A[k].Z); x = A[k].look(z[b], lambda _z, b=b: (P[b], L[b]))
            at[k] += [B.x[k, :2].copy()] * (len(A[k].Z) - m)                              # true position of a new place, only for marking
            if x is None:
                stop[k] = t
            else:
                go.append(b); fresh[k] = tgt is None or not np.array_equal(x, new[k]); new[k] = x
        tgt = new; g = live[go]
        if len(g):
            if memo is None:
                memo = N.norm(torch.zeros(5, 2, device=N.dv)).expand(n, 4, -1).clone()
            memo[torch.as_tensor(fresh, device=N.dv)] = N.norm(torch.zeros(5, 2, device=N.dv)); acts, mm = N.steer(tok[go], torch.as_tensor(tgt[g], device=N.dv), memo[g], steps=a.opt_steps, mode="all"); memo[g] = mm
            for b, k in enumerate(g):
                B.S.set_maze(B.w[k]); S = B.S.rollout(B.x[k], acts[b]); B.x[k] = S[-1]; seen[k] |= {tuple(c) for c in np.round(S[:, :2] - MID).astype(int) if not B.w[k][tuple(c)]}
        for k in range(n):
            cov[k, t] = len(seen[k]) / free[k]; places[k, t] = len(A[k].Z); path[k, t + 1] = B.x[k, :2]
        if (t + 1) % 10 == 0:
            print(f"step {(t + 1) * 5}: " + "  ".join(f"{w} {np.mean([cov[k, t] for k in range(n) if J[k][0] == w]):.3f}" for w in a.who) + f"  {time.time() - t0:.0f}s", flush=True)
    res = {}
    for w in a.who:
        q = [k for k in range(n) if J[k][0] == w]; c = cov[q]; ok, hop_ok, dup = [], [], []
        for k in q:
            C = [tuple(np.round(x - MID).astype(int)) for x in at[k]]; dup.append(len(C) / max(1, len(set(C)))); hop_ok += [abs(C[i][0] - C[j][0]) + abs(C[i][1] - C[j][1]) for i in range(len(C)) for s in range(4) if A[k].thru[i][s] > 0 for j in [int(A[k].to[i][s])] if j >= 0]
            ok.append(np.sum([x.sum() for x in A[k].thru]) / max(1, np.sum([x.sum() for x in A[k].thru]) + np.sum([x.sum() for x in A[k].stuck])))
        f = lambda t: [round(float(c[:, t // 5 - 1].mean()), 3), round(float(c[:, t // 5 - 1].std(ddof=1) / np.sqrt(len(q))), 3)] if len(q) > 1 else round(float(c[0, t // 5 - 1]), 3)
        res[w] = dict({f"covered_{t}": f(t) for t in (50, 100, 150, 200, 300, 600, 900, 1200) if t <= 5 * T}, places=round(float(np.mean([len(A[k].Z) for k in q])), 1), places_per_cell=round(float(np.mean(dup)), 2), connections_between_neighbours=round(float(np.mean(np.array(hop_ok) == 1)), 3), connections=len(hop_ok), same_cell=round(float(np.mean(np.array(hop_ok) == 0)), 3), moves_that_worked=round(float(np.mean(ok)), 3), stopped=round(float((stop[q] >= 0).mean()), 2))
        print("RESULT", w, json.dumps(res[w]), flush=True)
    (O / f"real{a.tag}.json").write_text(json.dumps(dict(args=vars(a), wall_s=round(time.time() - t0), results=res), indent=1)); np.savez_compressed(O / f"real{a.tag}.npz", cov=cov.astype(np.float32), places=places, path=path, who=np.array([w for w, _ in J]), maze=np.array([ti[m] for _, m in J]))
    (ROOT / "data" / "play_maps").mkdir(exist_ok=True); pickle.dump([dict(who=J[k][0], maze=ti[J[k][1]], map=A[k], at=np.array(at[k]), x=B.x[k]) for k in range(n)], open(ROOT / "data" / "play_maps" / f"real{a.tag}.pkl", "wb"))


if __name__ == "__main__":
    main()
