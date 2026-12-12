# Copied from system2/gate_g5_colour.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Gate G5 for the colour game (run sheet 11 Dec T5b): D (8 Dec three_ball.play_trial, symbols from the game
master) vs V (the same play_trial; vis and feedback from the perception module; the ant looks and touches).

    python experiments/tmaze_split/capped.py -- python experiments/friston_games/gate_g5_colour.py --walker perfect --games 8

60 trials, condition 'full', gamma 16, seeds as run_agents.py (world rng 1000 + g -> colours per trial, agent rng
5000 + g). Pass = bit-identical rule log posterior after each trial, the same commit trial, the same committed rule.
Also reports where D and V first differ and why (which touch / which feedback).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402

from ask.system2.friston_games import three_ball  # noqa: E402
from ask.system2.friston_games.walker import PerfectWalker  # noqa: E402

GAMMA = 16.0
TRIALS = 60


def trial_state(agent, rec, t):
    lp = agent.ms.log_post() if agent.committed is None else None
    return dict(trial=t + 1, log_post=None if lp is None else [float(x) for x in lp],
                committed=agent.committed, commit=rec.get("commit"), correct=rec["correct"],
                incorrect=rec["incorrect"])


def run(g, mode, walker_kind="perfect", sigma=0.2, trials=TRIALS):
    world_rng = np.random.default_rng(1000 + g)
    agent = three_ball.build(gamma=GAMMA, rng=np.random.default_rng(5000 + g))
    if mode == "V":
        from ask.envs.tmaze.tmaze_env import make_tmaze_env
        from ask.system2.play_vision import ColourWorld, play_trial_vision_colour
        env = make_tmaze_env(size=64, ob_type="states")
        env.reset(seed=0)
        expert = None
        if walker_kind == "expert":
            from ask.envs.tmaze.expert import Expert
            expert = Expert(env, sigma=sigma, seed=0)
        world = ColourWorld(env, walker_kind=walker_kind, expert=expert, sigma=sigma)
    states, recs = [], []
    for t in range(trials):
        cols = tuple(int(x) for x in world_rng.integers(3, size=3))
        if mode == "D":
            rec = three_ball.play_trial(agent, PerfectWalker(), cols)
        else:
            rec = play_trial_vision_colour(agent, world, cols, seed=100000 * g + t)
        recs.append(rec)
        states.append(trial_state(agent, rec, t))
    commit_trial = next((s["trial"] for s in states if s["commit"] is not None), None)
    true_m = agent.rules.index(three_ball.TRUE_RULE)
    summ = dict(commit_trial=commit_trial, committed=agent.committed, committed_true=agent.committed == true_m,
                accuracy=float(np.mean([r["correct"] > 0 for r in recs])))
    return states, recs, summ


def job(args):
    g, walker_kind, sigma, out = args
    t0 = time.time()
    dS, dR, dSum = run(g, "D")
    vS, vR, vSum = run(g, "V", walker_kind, sigma)
    first = next((i for i, (a, b) in enumerate(zip(dS, vS)) if json.dumps(a) != json.dumps(b)), None)
    why = None
    if first is not None:
        ds, vs = dR[first]["steps"], vR[first]["steps"]
        k = next((i for i, (a, b) in enumerate(zip(ds, vs)) if (a["u"], a["fb"], a["vis"]) != (b["u"], b["fb"], b["vis"])),
                 None)
        why = dict(trial=first + 1, step=k, D=ds[k] if k is not None else None,
                   V=vs[k] if k is not None else None, walk=vR[first]["walks"][k] if k is not None else None,
                   true_cols=vR[first]["true_cols"])
    touches = [w for r in vR for w in r["walks"] if "touch" in w]
    touch_wrong_colour = sum(1 for r in vR for w, s in zip(r["walks"], r["steps"]) if "touch" in w and
                             r["true_cols"][("left", "centre", "right").index(w["touch"])] != s["choice"] - 1)
    res = dict(game=g, walker=walker_kind, identical=first is None and dSum == vSum, first_diff_trial=(None if first is None else first + 1),
               D=dSum, V=vSum, why=why, touches=len(touches), touches_not_colour_X=touch_wrong_colour,
               seconds=round(time.time() - t0, 1))
    p = Path(out)
    p.mkdir(parents=True, exist_ok=True)
    (p / f"game{g:02d}.json").write_text(json.dumps(dict(summary=res, D=dict(states=dS, trials=dR),
                                                         V=dict(states=vS, trials=vR)), default=int))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker", choices=["perfect", "expert"], default="perfect")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or str(ROOT / "results" / "friston_games" / "G5" / f"colour_{a.walker}")
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, [(g, a.walker, a.sigma, out) for g in range(a.games)]))
    for r in res:
        print(json.dumps({k: r[k] for k in ("game", "identical", "first_diff_trial", "D", "V", "touches",
                                            "touches_not_colour_X")}), flush=True)
    n_id = sum(r["identical"] for r in res)
    summ = dict(identical=f"{n_id}/{len(res)}", seconds=round(time.time() - t0, 1),
                D_commit=[r["D"]["commit_trial"] for r in res], V_commit=[r["V"]["commit_trial"] for r in res],
                D_true=sum(r["D"]["committed_true"] for r in res), V_true=sum(r["V"]["committed_true"] for r in res),
                D_acc=round(float(np.mean([r["D"]["accuracy"] for r in res])), 4),
                V_acc=round(float(np.mean([r["V"]["accuracy"] for r in res])), 4))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "summary.json").write_text(json.dumps(dict(summary=summ, games=res), indent=1, default=int))
    print("G5 colour", a.walker, "PASS" if n_id == len(res) else "FAIL", json.dumps(summ))


if __name__ == "__main__":
    main()
