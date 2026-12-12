# Copied from system2/gate_g5_tmaze.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Gate G5 for the T-maze agents (run sheet 11 Dec T5, protocol 5.4): D (8 Dec play_trial, symbols from the game
master) vs V (the same play_trial, symbols from the perception module, the ant as the walker).

    python experiments/tmaze_split/capped.py -- python experiments/friston_games/gate_g5_tmaze.py --walker perfect
    python experiments/tmaze_split/capped.py -- python experiments/friston_games/gate_g5_tmaze.py --walker expert

Variants: tmaze2016; tmaze cue known; tmaze cue learned; tmaze cue learned + sophisticated learning.
Schedules: fig4 (32 trials), reversal (64), random (32). Seeds as in run_agents.py (world 1000 + g, agent 5000 + g).
For tmaze.* variants the context comes from the schedule here (run_agents.py drew it from the world rng; here the
same schedules are used for all variants, as the run sheet asks). Pass = every trial record (beliefs, G, action
probabilities, choices, outcomes) and the final counts (a, d) identical, compared as exact floats.
Writes results/friston_games/G5/<walker>/... and a summary JSON.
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

from ask.system2.friston_games import tmaze, tmaze2016  # noqa: E402
from ask.system2.friston_games.walker import PerfectWalker  # noqa: E402

VARIANTS = {
    "tmaze2016": None,
    "tmaze_known": dict(cue_known=True),
    "tmaze_learn": dict(cue_known=False),
    "tmaze_learn_soph": dict(cue_known=False, soph_learning=True),
}
SCHEDULES = {"fig4": 32, "reversal": 64, "random": 32, "r0": 32}
DEFAULT_SCHEDULES = "fig4,reversal,random"
GAMMA = 16.0                    # run_agents.py default (R0)


def contexts(kind, n, g, world_rng):
    """Context per trial. 'r0' draws each trial's context from the world rng, interleaved with the reward draws,
    exactly as run_agents.py did for R0 (so the numbers compare with results/friston_games/R0)."""
    if kind == "r0":
        for _ in range(n):
            yield int(world_rng.integers(2))
    else:
        yield from tmaze2016.schedule(kind, n, np.random.default_rng(7000 + g))


def make_agent(variant, g):
    agent_rng = np.random.default_rng(5000 + g)
    if variant == "tmaze2016":
        return tmaze2016.Agent2016(rng=agent_rng)
    return tmaze.build(gamma=GAMMA, rng=agent_rng, **VARIANTS[variant])


def final_params(agent):
    if isinstance(agent, tmaze2016.Agent2016):
        return dict(d=agent.d.tolist())
    m = agent.mods[0]
    return dict(d=np.asarray(agent.d).tolist(), a=(m.a.tolist() if m.learnable else None))


def run_D(variant, sched, g):
    world_rng = np.random.default_rng(1000 + g)
    agent = make_agent(variant, g)
    recs = []
    for ctx in contexts(sched, SCHEDULES[sched], g, world_rng):
        if variant == "tmaze2016":
            recs.append(tmaze2016.play_trial(agent, PerfectWalker(), ctx, world_rng))
        else:
            recs.append(tmaze.play_trial(agent, PerfectWalker(), ctx, world_rng))
    return recs, final_params(agent)


def run_V(variant, sched, g, walker_kind, sigma):
    from ask.envs.tmaze.tmaze_env import make_tmaze_env
    from ask.system2.play_vision import AntWorld, play_trial_vision, play_trial_vision_2016
    env = make_tmaze_env(size=64, ob_type="states")
    env.reset(seed=0)
    expert = None
    if walker_kind == "expert":
        from ask.envs.tmaze.expert import Expert
        expert = Expert(env, sigma=sigma, seed=0)
    world = AntWorld(env, walker_kind=walker_kind, expert=expert, sigma=sigma)
    world_rng = np.random.default_rng(1000 + g)
    agent = make_agent(variant, g)
    recs = []
    for t, ctx in enumerate(contexts(sched, SCHEDULES[sched], g, world_rng)):
        seed = 100000 * g + 1000 * list(SCHEDULES).index(sched) + t
        if variant == "tmaze2016":
            recs.append(play_trial_vision_2016(agent, world, ctx, world_rng, seed))
        else:
            recs.append(play_trial_vision(agent, world, ctx, world_rng, seed))
    env.close()
    return recs, final_params(agent)


def compare(d_recs, v_recs, d_par, v_par):
    diffs = []
    for t, (d, v) in enumerate(zip(d_recs, v_recs)):
        v = {k: x for k, x in v.items() if k != "walks"}
        if json.dumps(d, sort_keys=True) != json.dumps(v, sort_keys=True):
            diffs.append(t)
    same_len = len(d_recs) == len(v_recs)
    params_same = json.dumps(d_par, sort_keys=True) == json.dumps(v_par, sort_keys=True)
    return dict(identical=bool(same_len and not diffs and params_same), trials_differing=diffs,
                first_diff=(diffs[0] if diffs else None), params_identical=params_same)


def job(args):
    variant, sched, g, walker_kind, sigma, out = args
    t0 = time.time()
    d_recs, d_par = run_D(variant, sched, g)
    v_recs, v_par = run_V(variant, sched, g, walker_kind, sigma)
    cmp = compare(d_recs, v_recs, d_par, v_par)
    walks = [w for r in v_recs for w in r["walks"]]
    fails = [w for w in walks if w["arrived"] != w["dst"]]
    stat = lambda recs, k: float(np.mean([r[k] for r in recs]))
    res = dict(variant=variant, schedule=sched, game=g, walker=walker_kind, **cmp,
               D=dict(cue_first=stat(d_recs, "cue_first"), food=stat(d_recs, "food")),
               V=dict(cue_first=stat(v_recs, "cue_first"), food=stat(v_recs, "food")),
               walks=len(walks), walks_failed=len(fails), seconds=round(time.time() - t0, 1))
    p = Path(out) / variant / sched
    p.mkdir(parents=True, exist_ok=True)
    (p / f"game{g:02d}.json").write_text(json.dumps(dict(summary=res, D=dict(trials=d_recs, params=d_par),
                                                         V=dict(trials=v_recs, params=v_par))))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walker", choices=["perfect", "expert"], default="perfect")
    ap.add_argument("--games", type=int, default=4, help="games (seeds) per variant x schedule")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--schedules", default=DEFAULT_SCHEDULES)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or str(ROOT / "results" / "friston_games" / "G5" / a.walker)
    jobs = [(v, s, g, a.walker, a.sigma, out) for v in a.variants.split(",") for s in a.schedules.split(",")
            for g in range(a.games)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs))
    summ = {}
    for v in a.variants.split(","):
        rv = [r for r in res if r["variant"] == v]
        summ[v] = dict(identical=f"{sum(r['identical'] for r in rv)}/{len(rv)}",
                       D_cue_first=round(np.mean([r["D"]["cue_first"] for r in rv]), 4),
                       V_cue_first=round(np.mean([r["V"]["cue_first"] for r in rv]), 4),
                       D_food=round(np.mean([r["D"]["food"] for r in rv]), 4),
                       V_food=round(np.mean([r["V"]["food"] for r in rv]), 4),
                       walks=int(sum(r["walks"] for r in rv)), walks_failed=int(sum(r["walks_failed"] for r in rv)),
                       per_schedule={s: f"{sum(r['identical'] for r in rv if r['schedule'] == s)}/"
                                        f"{sum(1 for r in rv if r['schedule'] == s)}" for s in a.schedules.split(",")})
        print(v, json.dumps(summ[v]), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "summary.json").write_text(json.dumps(dict(summary=summ, jobs=res, seconds=round(time.time() - t0, 1)),
                                                       indent=1))
    ok = all(r["identical"] for r in res)
    print("G5", a.walker, "PASS" if ok else "FAIL", f"({sum(r['identical'] for r in res)}/{len(res)} identical)",
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
