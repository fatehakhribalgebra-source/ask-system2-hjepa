# Copied from experiments/friston_games/walk_test.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Step 5 of the Ant T-maze plan (R2): can the frozen H-JEPA walk between the four places, given a place's goal image?

6 pairs x 20 walks (10 each way, back and forth, no reset between walks). One process per pair (one World per
process on Windows). Reports success, env steps and seconds per walk, and whether the latent place (nearest exemplar
in z3) agrees with the true place: this sets the walk budget and the failure rate p for the games.

  python experiments/friston_games/walk_test.py                     # all 6 pairs, 20 walks each
  python experiments/friston_games/walk_test.py --pairs HC --walks 2 --budget 300   # smoke
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PAIRS = ['HC', 'HA', 'HB', 'CA', 'CB', 'AB']


def one_pair(a):
    from ask.system1.ant_walker import PLACES, AntWalker
    src, dst = PLACES.index(a.pair[0]), PLACES.index(a.pair[1])
    log = []
    w = AntWalker(seed=a.seed, budget=a.budget, tol=a.tol, log=log, checkpoints=not a.no_checkpoints)
    try:
        w.place_at(src)
        here = src
        for i in range(a.walks):
            target = dst if i % 2 == 0 else src
            if here != target:
                here = w.walk(here, target)
            else:                                                   # last walk failed and left the ant at target
                here = w.walk(here, dst if target == src else src)
            print(json.dumps(log[-1]), flush=True)
    finally:
        w.close()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f'pair_{a.pair}.json').write_text(json.dumps(log, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', nargs='+', default=PAIRS)
    ap.add_argument('--pair', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--walks', type=int, default=20)
    ap.add_argument('--budget', type=int, default=0, help='env steps per leg; 0 = open (safety cap 3000)')
    ap.add_argument('--tol', type=float, default=1.5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-checkpoints', action='store_true', help='aim straight at the place (no route through H)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    a.out = a.out or str(ROOT / 'results' / 'friston_games' / ('R2_walk_test' + ('_direct' if a.no_checkpoints else '')))
    if a.pair:
        return one_pair(a)
    for p in a.pairs:
        cmd = [sys.executable, __file__, '--pair', p, '--walks', str(a.walks), '--budget', str(a.budget),
               '--tol', str(a.tol), '--seed', str(a.seed), '--out', a.out] + (['--no-checkpoints'] if a.no_checkpoints else [])
        print(' '.join(cmd), flush=True)
        subprocess.run(cmd, check=False)
    rows = []
    for p in a.pairs:
        f = pathlib.Path(a.out) / f'pair_{p}.json'
        if f.exists():
            L = json.loads(f.read_text())
            ok = [r for r in L if r['reached']]
            rows.append(dict(pair=p, walks=len(L), reached=len(ok), p_fail=round(1 - len(ok) / max(len(L), 1), 3),
                             steps_mean=round(sum(r['steps'] for r in ok) / max(len(ok), 1), 1),
                             seconds_mean=round(sum(r['seconds'] for r in L) / max(len(L), 1), 1),
                             latent_agrees=sum(r['latent_place'] == r['arrived'] for r in L)))
    (pathlib.Path(a.out) / 'summary.json').write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
