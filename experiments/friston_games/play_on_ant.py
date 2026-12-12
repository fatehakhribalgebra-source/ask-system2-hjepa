# Copied from experiments/friston_games/play_on_ant.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Step 6 of the Ant T-maze plan: the Friston games with the frozen ant H-JEPA as System 1 (and replays).

  python experiments/friston_games/play_on_ant.py --game tmaze --cond known --trials 4 --out results/friston_games/ant_replay/tmaze
  python experiments/friston_games/play_on_ant.py --game threeball --cond full --trials 2 --out results/friston_games/ant_replay/threeball

Saves: map.npz (what System 2 holds: exemplar frames, xy, z1-z3 per place), trials.json (per step: action, G,
beliefs, outcomes; per trial: counts / rule posterior), walks.npz (frames and xy path of every walk), walks.json.
Every trial starts at H; the walk back to H between trials is logged as a return walk (not a System 2 decision).
One game per process (one World per process on Windows).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.friston_games.run_agents import TMAZE, THREEBALL, tmaze_ctx  # noqa: E402
from ask.system2.friston_games import three_ball, tmaze  # noqa: E402
from ask.system1.ant_walker import AntWalker  # noqa: E402


class _replay:
    """Feeds a recorded trial back into the agent: the recorded action at each step and the recorded arrival."""

    def __init__(self, agent, steps):
        self.us = [s['u'] for s in steps]
        self.arr = [s['arrived'] for s in steps]
        act = agent.act

        def fixed_act():
            u, G, p = act()
            return self.us.pop(0), G, p
        agent.act = fixed_act
        self.agent, self.orig = agent, act

    def walk(self, src, dst):
        place = self.arr.pop(0)
        if not self.arr:
            self.agent.act = self.orig
        return place


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', choices=['tmaze', 'threeball'], required=True)
    ap.add_argument('--cond', default=None)
    ap.add_argument('--trials', type=int, default=4)
    ap.add_argument('--game-seed', type=int, default=0)
    ap.add_argument('--budget', type=int, default=0, help='env steps per leg; 0 = open (safety cap 700)')
    ap.add_argument('--tol', type=float, default=1.5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-checkpoints', action='store_true', help='aim straight at the place (no route through H)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--resume-from', default=None,
                    help='threeball: trials.json of an earlier run; its trials are replayed into the agent '
                         '(same actions, arrivals, feedback) and play continues with the next trial')
    ap.add_argument('--after-commit', type=int, default=-1,
                    help='threeball: stop this many trials after System 2 commits to a rule (-1 = never stop early)')
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    world_rng = np.random.default_rng(1000 + a.game_seed)
    agent_rng = np.random.default_rng(5000 + a.game_seed)
    log = []
    w = AntWalker(seed=a.seed, budget=a.budget, tol=a.tol, log=log, checkpoints=not a.no_checkpoints)
    w.save_map(out / 'map.npz')
    recs = []
    try:
        w.place_at(0)
        if a.game == 'tmaze':
            agent = tmaze.build(rng=agent_rng, **TMAZE[a.cond or 'known'])
        else:
            agent = three_ball.build(rng=agent_rng, **THREEBALL[a.cond or 'full'])
        start = 0
        if a.resume_from:
            assert a.game == 'threeball'
            old = json.loads(pathlib.Path(a.resume_from).read_text())['trials']
            for r in old:
                cols = tuple(int(x) for x in world_rng.integers(3, size=3))   # keep the world's colour sequence
                assert list(cols) == r['cols'], (cols, r['cols'])
                rep = _replay(agent, r['steps'])
                r2 = three_ball.play_trial(agent, rep, cols)
                assert [s['u'] for s in r2['steps']] == [s['u'] for s in r['steps']]
                r['replayed'] = True
                recs.append(r)
                print(json.dumps({'replayed': r['trial'], 'log_odds': r2.get('log_odds'), 'n_plausible': r2.get('n_plausible')}), flush=True)
            start = len(old)
            w.place = 0
        for t in range(start, a.trials):
            if w.place != 0:
                w.walk(w.place, 0)
                log[-1]['return'] = True
                if w.place != 0:                       # return walk failed (ant stuck): put it back at H
                    w.place_at(0)
                    log[-1]['reset_to_H'] = True
            n0 = len(log)
            if a.game == 'tmaze':
                ctx = tmaze_ctx(a.cond or 'known', world_rng)
                r = tmaze.play_trial(agent, w, ctx, world_rng)
            else:
                cols = tuple(int(x) for x in world_rng.integers(3, size=3))
                r = three_ball.play_trial(agent, w, cols)
            r['trial'] = t + 1
            r['walks'] = list(range(n0, len(log)))
            recs.append(r)
            print(json.dumps({k: v for k, v in r.items() if k not in ('steps',)}), flush=True)
            (out / 'trials.json').write_text(json.dumps(dict(game=a.game, cond=a.cond, trials=recs), indent=1))
            (out / 'walks.json').write_text(json.dumps(log, indent=1))
            w.save_walks(out / 'walks.npz')
            if a.game == 'threeball' and a.after_commit >= 0 and agent.committed is not None:
                commit_at = next(x['trial'] for x in recs if x.get('commit') is not None)
                if t + 1 >= commit_at + a.after_commit:
                    break
    finally:
        w.close()


if __name__ == '__main__':
    main()
