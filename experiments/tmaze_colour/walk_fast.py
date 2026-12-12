# Copied from experiments/tmaze_colour/walk_fast.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Walks of the ant between the T-maze places with the level-3 planner scored in the fast SVReg head (--l3 fast) or in
H-JEPA's own z3 (--l3 hjepa). Same walker, places, exemplars, seeds and routes (through H) as the 8 Dec games.

  python experiments/tmaze_colour/walk_fast.py --l3 fast --out results/tmaze_colour/walks_fast
-> walks.json (reached, steps, seconds per walk), walks.npz (frames + xy path), map.npz; same format as the games, so
   make_replay_top-style views can be made from it.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.tmaze_colour.play_colour import load_head  # noqa: E402
from ask.system1.ant_walker import PLACES, AntWalker  # noqa: E402
from ask.system1.route_walker import RouteWalker  # noqa: E402
from ask.system1.fast_l3_cost import use_fast_l3  # noqa: E402

SEQ = 'CAHBHCHAHB'          # the moves of a few T-maze trials: to C, to an arm, back to H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--l3', choices=['fast', 'hjepa', 'l3svreg'], default='fast')
    ap.add_argument('--seq', default=SEQ)
    ap.add_argument('--head', default=str(ROOT / 'checkpoints' / 'tmaze_colour' / 'fast_l3_D384_lam30.pt'))
    ap.add_argument('--budget', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cells', action='store_true', help='route System 2: a checkpoint at every maze cell on the way')
    ap.add_argument('--ckpt', default=None, help='another H-JEPA checkpoint (normalizer.pt next to it), e.g. L3 retrained')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []
    W = RouteWalker if a.cells else AntWalker
    w = W(seed=a.seed, budget=a.budget, log=log, ckpt=a.ckpt)
    try:
        if a.l3 == 'fast':
            m3 = use_fast_l3(w, load_head(a.head, w.torch))
            print('fast L3 cost on level', getattr(m3, 'level', '?'), flush=True)
        w.save_map(out / 'map.npz')
        w.place_at(0)
        for dst in a.seq:
            j = PLACES.index(dst)
            w.walk(w.place, j)
            if w.place != j and j == 0:                        # as the games: a failed return puts the ant back at H
                w.place_at(0)
                log[-1]['reset_to_H'] = True
            print(json.dumps(log[-1]), flush=True)
            (out / 'walks.json').write_text(json.dumps(dict(l3=a.l3, walks=log), indent=1))
            w.save_walks(out / 'walks.npz')
        ok = [x['reached'] for x in log]
        st = [x['steps'] for x in log if x['reached']]
        summ = dict(l3=a.l3, ckpt=a.ckpt, reached=f'{sum(ok)}/{len(ok)}', median_steps_reached=float(np.median(st)) if st else None,
                    total_steps=int(sum(x['steps'] for x in log)), seconds=round(sum(x['seconds'] for x in log), 1))
        (out / 'walks.json').write_text(json.dumps(dict(l3=a.l3, summary=summ, walks=log), indent=1))
        print('SUMMARY', json.dumps(summ), flush=True)
    finally:
        w.close()


if __name__ == '__main__':
    main()
