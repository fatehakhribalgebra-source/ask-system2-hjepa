# Copied from experiments/friston_games/run_agents.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Runs R0 / R1 of the Ant T-maze games plan (8 Dec 2026): System 2 agents alone, with a perfect or failing walker.

  python experiments/friston_games/run_agents.py --game tmaze --cond known --games 64 --trials 32
  python experiments/friston_games/run_agents.py --game threeball --cond full --games 64 --trials 64 --walker-p 0.1

Conditions
  tmaze:     known (cue known), learn (cue meaning learned), noig (cue known, no information gain: expect ~50 %)
  threeball: full (states + parameters + models), no_models, states_only (paper's "without models and parameters":
             19.4 -> 28.5 trials), none (no information gain: about half fail within 64 trials)
Same seeds across conditions = the same sequence of cues / ball colours per game (paired, as in the paper's Fig. 7).
Writes one JSON per game and summary.json under --out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ask.system2.friston_games import three_ball, tmaze  # noqa: E402
from ask.system2.friston_games.walker import NoisyWalker, PerfectWalker  # noqa: E402

TMAZE = dict(known=dict(cue_known=True), learn=dict(cue_known=False),
             noig=dict(cue_known=True, use_states=False, use_params=False, use_models=False, branch=False),
             noig_soph=dict(cue_known=True, use_states=False, use_params=False, use_models=False),
             dlearn=dict(cue_known=True), dlearn90=dict(cue_known=True),          # papers' learning: context prior d
             learn_soph=dict(cue_known=False, soph_learning=True))                 # cue meaning, sophisticated learning
TMAZE_P_A = dict(dlearn=1.0, dlearn90=0.9)     # world: P(food in A) per trial; others 0.5 with the shared stream


def tmaze_ctx(cond, world_rng):
    pa = TMAZE_P_A.get(cond)
    if pa is None:
        return int(world_rng.integers(2))
    return 0 if world_rng.random() < pa else 1
THREEBALL = dict(full={}, no_models=dict(use_models=False), states_only=dict(use_models=False, use_params=False),
                 none=dict(use_models=False, use_params=False, use_states=False))


def run_game(args_tuple):
    game, cond, g, trials, p, gamma, out, count = args_tuple
    world_rng = np.random.default_rng(1000 + g)                    # cues / colours: shared across conditions
    agent_rng = np.random.default_rng(5000 + g)
    walk_rng = np.random.default_rng(9000 + g)
    walker = PerfectWalker() if p == 0 else NoisyWalker(p, walk_rng)
    t0 = time.time()
    recs = []
    if game == 'tmaze':
        agent = tmaze.build(gamma=gamma, rng=agent_rng, **TMAZE[cond])
        for t in range(trials):
            ctx = tmaze_ctx(cond, world_rng)
            recs.append(tmaze.play_trial(agent, walker, ctx, world_rng))
        res = dict(food=float(np.mean([r['food'] for r in recs])),
                   arm_correct=float(np.mean([r['arm_correct'] for r in recs])),
                   cue_first=float(np.mean([r['cue_first'] for r in recs])))
    else:
        agent = three_ball.build(gamma=gamma, rng=agent_rng, **THREEBALL[cond])
        true_m = agent.rules.index(three_ball.TRUE_RULE)
        discovery, wrong = None, False
        for t in range(trials):
            cols = tuple(int(x) for x in world_rng.integers(3, size=3))
            r = three_ball.play_trial(agent, walker, cols, count=count)
            r['trial'] = t + 1
            recs.append(r)
            if 'commit' in r:
                if r['commit'] == true_m:
                    discovery = t + 1
                else:
                    wrong = True
        score = sum(r['correct'] - r['incorrect'] for r in recs)
        res = dict(discovery=discovery if discovery else 64, discovered=discovery is not None, wrong_commit=wrong,
                   score=int(score), committed=agent.committed,
                   committed_rule=three_ball.rule_text(agent.rules[agent.committed]) if agent.committed is not None else None)
    res.update(game=g, seconds=round(time.time() - t0, 1))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f'game{g:02d}.json').write_text(json.dumps(dict(summary=res, trials=recs)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', choices=['tmaze', 'threeball'], required=True)
    ap.add_argument('--cond', required=True)
    ap.add_argument('--games', type=int, default=64)
    ap.add_argument('--first', type=int, default=0, help='first game index (seeds are per game index)')
    ap.add_argument('--trials', type=int, default=None)
    ap.add_argument('--walker-p', type=float, default=0.0)
    ap.add_argument('--gamma', type=float, default=16.0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--count', choices=['final', 'filtered'], default='final',
                    help='three-ball counts: end-of-trial colour belief (final) or the belief at each time point')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    trials = a.trials or (32 if a.game == 'tmaze' else 64)
    out = a.out or str(ROOT / 'results' / 'friston_games' / ('R0' if a.walker_p == 0 else 'R1') /
                       f'{a.game}_{a.cond}_p{a.walker_p:g}')
    jobs = [(a.game, a.cond, g, trials, a.walker_p, a.gamma, out, a.count) for g in range(a.first, a.first + a.games)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run_game, jobs))
    if a.game == 'tmaze':
        summ = {k: round(float(np.mean([r[k] for r in res])), 4) for k in ('food', 'arm_correct', 'cue_first')}
    else:
        d = np.array([r['discovery'] for r in res])
        summ = dict(discovery_mean=round(float(d.mean()), 2), discovery_median=float(np.median(d)),
                    discovered=int(sum(r['discovered'] for r in res)), wrong_commits=int(sum(r['wrong_commit'] for r in res)),
                    score_mean=round(float(np.mean([r['score'] for r in res])), 1))
    summ.update(game=a.game, cond=a.cond, games=a.games, trials=trials, walker_p=a.walker_p, gamma=a.gamma)
    (Path(out) / 'summary.json').write_text(json.dumps(dict(summary=summ, games=res), indent=1))
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
