"""v2's place map + the trust rule (system2/level2.py) in mazes the map was not made from: what does it believe after n tasks?
LOGIC ONLY, as closed_test.py: real physics and the real map (counted in 'original'), the saved rule weights, but the agent
is TOLD its position and moves with a simple controller. No vision, no MPC-GD. (3 Dec 2026)

Tasks: random start/goal cells that are free in this maze AND in the original (the map has no places elsewhere), 60 model
steps, 10 tasks in a row, keeping what was learned. Same tasks for the three agents: fixed (v2's map as it is), counts
(failures only), learned (trust rule).

python experiments/pointmaze_ts/trust_maps_fig.py --world closed|new|rand00|rand01|original [--lives 60]   -> one npz each
python experiments/pointmaze_ts/trust_maps_fig.py --draw -> results/pointmaze_ts/level2/{trust_maps.png, trust_maps.json}
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "pointmaze_ts" / "level2"
WORLDS = {"original": "original (map made here)", "closed": "one corridor closed", "new": "new maze", "rand00": "random maze 1", "rand01": "random maze 2"}
AGENTS = {"fixed": "v2 map as it is", "counts": "v2 + counting failures", "learned": "v2 + trust rule"}
SHOW = (0, 1, 3, 10)                                                # beliefs kept after this many tasks


def run(world, lives, tasks, budget):
    from experiments.pointmaze_ts import closed_test as ct
    from experiments.pointmaze_ts.many_mazes import held_out
    from system2.level2 import NAMES, Level2
    from system2.place_graph import PlaceGraph
    w = ct.ORIG if world == "original" else np.asarray(held_out()[world]).astype(bool)
    Z, S, EP, dv = ct.load_map_data()
    pg = PlaceGraph(seed=0, **ct.LADDER["pg_BAC"]).fit(Z[~dv], EP[~dv], Z_dev=Z[dv], EP_dev=EP[dv])
    xy = S[~dv][:, :2]; ex = xy[pg.ex_idx].astype(float); body = ct.Body(pg, xy, pg.labels)
    rule = json.loads((OUT / "closed_test_oracle.json").read_text())["rule"]; weights = np.array([rule[n] for n in NAMES])
    E = np.argwhere(np.isfinite(pg.edge_cost()) & ~np.eye(pg.K, dtype=bool))
    cut = np.array([ct.blocked(ex[i], ex[j], w & ~ct.ORIG) for i, j in E])
    ok = {a: np.zeros((lives, tasks), bool) for a in AGENTS}; bel = np.zeros((lives, len(SHOW), len(E)), np.float32)
    for l in range(lives):
        T = ct.random_tasks(w, tasks, np.random.default_rng(100 + l))
        for a in AGENTS:
            ag = Level2(pg, a, weights); body.sim.set_maze(w); ag.new_world(); snap = [ag.p_open()[E[:, 0], E[:, 1]]]
            keep = ag.new_world; ag.new_world = lambda: None        # life() would empty the memory: run it task by task
            for k, t in enumerate(T):
                ok[a][l, k] = ct.life(ag, body, w, [t], ex, budget, np.random.default_rng(1000 * l + k))[0]["ok"]
                if k + 1 in SHOW:
                    snap.append(ag.p_open()[E[:, 0], E[:, 1]])
            if a == "learned":
                bel[l] = snap
        print(world, "life", l + 1, {a: round(float(v[:l + 1].mean()), 2) for a, v in ok.items()}, flush=True)
    np.savez_compressed(OUT / f"trust_{world}.npz", w=w, orig=ct.ORIG, ex=ex, E=E, cut=cut, bel=bel, **{f"ok_{a}": v for a, v in ok.items()})


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle
    D = {n: dict(np.load(OUT / f"trust_{n}.npz")) for n in WORLDS}
    show = [n for n in WORLDS if n != "original"]; res = {}
    fig, A = plt.subplots(len(show), len(SHOW) + 2, figsize=(3.1 * (len(SHOW) + 2), 3.2 * len(show)), dpi=100)
    for i, n in enumerate(show):
        d = D[n]; seg = d["ex"][d["E"]]
        for j in range(len(SHOW) + 2):
            a = A[i, j]
            if j == len(SHOW) + 1:
                for k, c in zip(AGENTS, ("#888888", "#e07b1a", "#2a6fdb")):
                    y = d[f"ok_{k}"].mean(0); a.plot(range(1, len(y) + 1), 100 * y, "o-", color=c, ms=4, label=AGENTS[k])
                a.set_ylim(0, 102); a.grid(alpha=0.3); a.yaxis.tick_right()
                if i == 0:
                    a.set_title(f"success per task, {len(d['ok_fixed'])} lives (%)", fontsize=10)
                    a.legend(fontsize=7.5, loc="lower right")
                if i == len(show) - 1:
                    a.set_xlabel("task number")
                continue
            p = np.where(d["cut"], 0, 1.0) if j == len(SHOW) else d["bel"][0, j]
            o = np.argsort(-p)                                      # distrusted connections on top
            a.add_collection(LineCollection(seg[o], array=p[o], cmap="RdYlGn", clim=(0, 1), lw=0.8, alpha=0.7, zorder=4))
            for x, y in np.argwhere(d["w"]):
                a.add_patch(Rectangle((x - 0.7, y - 0.7), 1, 1, color="#3d4451", lw=0, zorder=2))
            for x, y in np.argwhere(d["orig"] & ~d["w"]):           # opened since: the map has nothing here
                a.add_patch(Rectangle((x - 0.7, y - 0.7), 1, 1, fc="#cfe3ff", ec="#2a6fdb", hatch="//", lw=0, zorder=1))
            a.set_xlim(-0.7, 7.3); a.set_ylim(-0.7, 7.3); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
            if i == 0:
                a.set_title("TRUTH: green works, red is blocked" if j == len(SHOW) else f"belief after {SHOW[j]} task{'s' * (SHOW[j] != 1)}", fontsize=10)
            if j == 0:
                a.set_ylabel(WORLDS[n], fontsize=12)
    fig.suptitle("v2's map of the ORIGINAL maze, carried into other mazes. Lines = its connections: green = trusted, red = not trusted. "
                 "Blue = open now, but not in the map.\nLogic test: the agent is told its position and uses a simple controller.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965)); fig.savefig(OUT / "trust_maps.png"); plt.close(fig)
    for n, d in D.items():
        r = res[n] = {k: dict(first=round(float(d[f"ok_{k}"][:, 0].mean()), 2), last3=round(float(d[f"ok_{k}"][:, -3:].mean()), 2), all=round(float(d[f"ok_{k}"].mean()), 2)) for k in AGENTS}
        b, c = d["bel"][:, -1], d["cut"]
        r.update(lives=len(d["ok_fixed"]), blocked_share=round(float(c.mean()), 2), cells_not_in_map=int((d["orig"] & ~d["w"]).sum()), free_cells=int((~d["w"]).sum()),
                 trust_start=round(float(d["bel"][:, 0].mean()), 2), trust_end_open=round(float(b[:, ~c].mean()), 2), trust_end_blocked=round(float(b[:, c].mean()), 2) if c.any() else None)
    (OUT / "trust_maps.json").write_text(json.dumps(res, indent=1))
    for n, r in res.items():
        print(n, r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=list(WORLDS)); ap.add_argument("--draw", action="store_true")
    ap.add_argument("--lives", type=int, default=60); ap.add_argument("--tasks", type=int, default=10); ap.add_argument("--budget", type=int, default=60)
    a = ap.parse_args()
    draw() if a.draw else run(a.world, a.lives, a.tasks, a.budget)
