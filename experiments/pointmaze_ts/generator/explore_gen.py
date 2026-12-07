"""The curiosity loop with the maze generator (7 Dec 2026): C5 of everything_in_drawings.html, one move at a time.

Every tick: picture -> long_f05 latent -> code (the generator's codebook); the walk so far (code, move, code, ...) is the
prompt; for each of the 4 moves the generator says which code comes next; the move it is least sure about is the one
that teaches most (information gain, one move ahead, as in Friston et al. 2512.21129); the ball makes that move; the new
code is appended. No goal: pure exploring. The maze is never shown to the agent; true positions only mark coverage.

A move is executed as the push-and-brake hop of play_world.py (one cell on open ground), the same move the generator's
training walks are made of. Steering to a target latent with H-JEPA comes later.

Who chooses the move (same mazes, same starts, same number of moves):
  random    any of the 4
  untried   a move not yet tried from the code it sees now, else any (counting, no generator)
  curious   the move whose next code the generator is least sure about (entropy of its prediction)
  novel     the move the generator thinks most likely leads to a code not seen yet in this walk

python experiments/pointmaze_ts/generator/explore_gen.py [--family random|corridor] [--moves 60] [--starts 3]
-> results/pointmaze_ts/generator/explore_<view><family>.json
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

from experiments.pointmaze_ts.generator.maze_generator import DATA, DIRS, OUT, tag, test_mazes
from experiments.pointmaze_ts.many_mazes import Sim
from experiments.pointmaze_ts.play_world import HOP, MID, Body

WHO = ("random", "untried", "curious", "novel", "curious_b")
# curious_b: the generator is only the prior b over where a move leads; the real outcomes in this maze are counts a that
# take over as the walk grows (C4 / prompt_model_aif.html: "real counts in this maze take over"). Belief for (code, move):
# (w * p_generator + counts of the codes it really led to) / (w + tries), w = --w tries; choose the most uncertain move.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="raw")
    ap.add_argument("--family", default="random", choices=["random", "corridor"])
    ap.add_argument("--renders", default="centre", choices=["centre", "play"])
    ap.add_argument("--moves", type=int, default=60)
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--w", type=float, default=1.0, help="how many real tries the generator's guess is worth (curious_b)")
    a = ap.parse_args()
    names, walls = test_mazes(a.family)
    sel = [i for i, n in enumerate(names) if n.startswith("rand")]; walls = [walls[i] for i in sel]
    rng = np.random.default_rng(0)
    starts = [(m, tuple(np.argwhere(~walls[m])[rng.integers((~walls[m]).sum())])) for m in range(len(walls)) for _ in range(a.starts)]
    agents = [(w, m, c) for w in WHO for m, c in starts]                                  # every policy gets the same mazes and starts
    n = len(agents)
    sim = Sim()                                                                              # the renderer before World() (handoff trap)
    B = Body([walls[m] for _, m, _ in agents], [np.r_[np.array(c) + MID, 0.0, 0.0] for _, _, c in agents], sim)

    import torch
    from experiments.pointmaze_ts.generator.maze_generator_moves import model
    from experiments.pointmaze_ts.play_world import Jepa
    J = Jepa("long_f05"); dv = J.dv
    cells = np.load(DATA / f"cells_{tag(a)}.npz"); K = int(cells["K"])
    Cf = torch.as_tensor(cells["fine_centroids"], device=dv); f2c = torch.as_tensor(cells["fine_to_code"], device=dv)
    mean = torch.as_tensor(cells["mean"], device=dv); proj = torch.as_tensor(cells["proj"], device=dv)
    net = model(K).to(dv); net.load_state_dict(torch.load(DATA / f"genmv_{tag(a)}.pt", map_location=dv)["model"]); net.eval()

    def codes_now():
        pics = B.pictures(range(n)); assert pics.std() > 5, "black frames"
        z = J.vis(J.see(pics, B.x)); y = (z - mean) @ proj.T
        return f2c[((Cf ** 2).sum(1)[None] - 2 * y @ Cf.T).argmin(1)].cpu().numpy()

    def predict(C, D):
        """C (n, t+1) codes, D (n, t) moves -> next-code probabilities for each of the 4 moves (n, 4, K)"""
        t = C.shape[1]; seq = np.empty((n, 2 * t - 1), np.int64); seq[:, 0::2] = C; seq[:, 1::2] = K + D
        x = np.concatenate([np.full((n, 1), K + 4), seq], 1)[:, None].repeat(4, 1)
        x = np.concatenate([x, (K + np.arange(4))[None, :, None].repeat(n, 0)], 2).reshape(n * 4, -1)
        with torch.no_grad():
            p = torch.softmax(net(torch.as_tensor(x[:, -2 * 64:], device=dv)).float()[:, -1], -1)
        return p.reshape(n, 4, K)

    cell = lambda: np.round(B.x[:, :2] - MID).astype(int)
    seen_cells = [{tuple(c)} for c in cell()]; C = codes_now()[:, None]; D = np.zeros((n, 0), np.int64)
    traj = [[tuple(c)] for c in cell()]                                                       # true cells, for the diagnostics only
    curve = {w: [] for w in WHO}; info_trace = {w: [] for w in WHO}; t0 = time.time()
    for t in range(a.moves):
        p = predict(C, D); H = -(p * torch.log(p + 1e-12)).sum(-1).cpu().numpy()                 # (n, 4) entropy per move
        seen_codes = [set(r.tolist()) for r in C]
        new_mass = np.array([[float(p[i, k, list(seen_codes[i])].sum()) for k in range(4)] for i in range(n)]); new_mass = 1 - new_mass
        choice = np.empty(n, np.int64)
        for i, (w, _m, _c) in enumerate(agents):
            r = rng.random(4) * 1e-6
            if w == "random":
                choice[i] = rng.integers(4)
            elif w == "untried":
                tried = {int(D[i, s]) for s in range(D.shape[1]) if C[i, s] == C[i, -1]}
                free = [k for k in range(4) if k not in tried]; choice[i] = free[rng.integers(len(free))] if free else rng.integers(4)
            elif w == "curious":
                choice[i] = int(np.argmax(H[i] + r))
            elif w == "curious_b":
                Hb = np.empty(4)
                for k in range(4):
                    led = [int(C[i, s + 1]) for s in range(D.shape[1]) if C[i, s] == C[i, -1] and D[i, s] == k]
                    q = a.w * p[i, k].cpu().numpy()
                    for c in led:
                        q[c] += 1.0
                    q /= q.sum(); Hb[k] = float(-(q[q > 0] * np.log(q[q > 0])).sum())
                choice[i] = int(np.argmax(Hb + r))
            else:
                choice[i] = int(np.argmax(new_mass[i] + r))
        for i in range(n):                                                                    # push and brake: one cell on open ground
            u = HOP * np.array(DIRS[choice[i]], float)
            for s in (u, u, -u, -u):
                B.step(i, np.repeat(s[None], 5, 0))
        for i, c in enumerate(cell()):
            seen_cells[i].add(tuple(c)); traj[i].append(tuple(c))
        C = np.concatenate([C, codes_now()[:, None]], 1); D = np.concatenate([D, choice[:, None]], 1)
        for w in WHO:
            q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == w]
            curve[w].append(float(np.mean([len(seen_cells[i]) / (~walls[agents[i][1]]).sum() for i in q])))
            info_trace[w].append(float(np.mean(H[q, choice[q]])))
        if (t + 1) % 10 == 0:
            print(f"  move {t + 1}: " + "  ".join(f"{w} {curve[w][-1]:.3f}" for w in WHO) + f"  {time.time() - t0:.0f} s", flush=True)

    # diagnostics: does one real cell give one code? how often does a move change the cell? how often is a move repeated?
    cells_hist = None
    codes_per_cell, moved, repeats = {}, {}, {}
    for w in WHO:
        q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == w]; cpc, mv, rp = [], [], []
        for i in q:
            m_ = agents[i][1]
            sim.set_maze(walls[m_])
            path = traj[i]; per = {}
            for s, c in zip(path, C[i]):
                per.setdefault(s, set()).add(int(c))
            cpc.append(np.mean([len(v) for v in per.values()]))
            mv.append(np.mean([path[s + 1] != path[s] for s in range(len(path) - 1)]))
            pairs = [(path[s], int(D[i, s])) for s in range(D.shape[1])]; rp.append(1 - len(set(pairs)) / len(pairs))
        codes_per_cell[w], moved[w], repeats[w] = round(float(np.mean(cpc)), 3), round(float(np.mean(mv)), 3), round(float(np.mean(rp)), 3)
    print("CODES PER CELL", json.dumps(codes_per_cell), "\nMOVES THAT CHANGED CELL", json.dumps(moved), "\nREPEATED (cell, move)", json.dumps(repeats), flush=True)
    marks = [m for m in (15, 30, 60) if m <= a.moves]
    res = dict(view=a.view, family=a.family, mazes=len(walls), starts_per_maze=a.starts, moves=a.moves,
               coverage={w: {str(m): round(curve[w][m - 1], 4) for m in marks} for w in WHO},
               entropy_of_chosen_move={w: {str(m): round(info_trace[w][m - 1], 4) for m in marks} for w in WHO},
               codes_per_real_cell=codes_per_cell, moves_that_changed_cell=moved, repeated_cell_move=repeats,
               curve=curve, note="coverage = share of the maze's free cells visited (true positions, marking only); one hop = 20 env steps")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"explore_{tag(a)}.json").write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps(res["coverage"]), flush=True)


if __name__ == "__main__":
    main()
