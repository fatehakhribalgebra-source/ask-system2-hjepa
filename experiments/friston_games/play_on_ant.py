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
from system2.friston_games import three_ball, tmaze  # noqa: E402
from system2.friston_games.ant_walker import AntWalker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', choices=['tmaze', 'threeball'], required=True)
    ap.add_argument('--cond', default=None)
    ap.add_argument('--trials', type=int, default=4)
    ap.add_argument('--game-seed', type=int, default=0)
    ap.add_argument('--budget', type=int, default=0, help='env steps per leg; 0 = open (safety cap 3000)')
    ap.add_argument('--tol', type=float, default=1.5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-checkpoints', action='store_true', help='aim straight at the place (no route through H)')
    ap.add_argument('--out', required=True)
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
        for t in range(a.trials):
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
    finally:
        w.close()


if __name__ == '__main__':
    main()
