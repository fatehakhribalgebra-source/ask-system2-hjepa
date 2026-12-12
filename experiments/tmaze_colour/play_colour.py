# Copied from experiments/tmaze_colour/play_colour.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""The 8 Dec T-maze on the ant (play_on_ant.py), with the game master replaced by a coloured screen (11 Dec).

Same agent (ask/system2/friston_games/tmaze.py, unchanged), same walker (frozen ant_hjepa_l3 seed 42, AntWalker), same
seeds. The only change: on arrival the world does not hand System 2 a symbol. It shows a screen
(ask/system2/friston_games/colour_screen.py); System 2 encodes the screen (H-JEPA encoder -> z3 -> fast L3 head) and takes
the nearest recorded screen latent as the outcome. The true outcome is logged next to the perceived one.

Before the game: a screen check. Exemplars are recorded at the 20 place poses of the walker's map; the test uses 20 NEW
settled poses (5 per place). Accuracy and margins for the frozen z3 and the fast head. If the static screens are
confused (accuracy < 100 % in the chosen space), flash mode is checked and used instead.

  python experiments/tmaze_colour/play_colour.py --cond known --trials 6 --out results/tmaze_colour/known
  python experiments/tmaze_colour/play_colour.py --check-only --out results/tmaze_colour/check
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.friston_games.run_agents import TMAZE, tmaze_ctx  # noqa: E402
from ask.system2.friston_games import tmaze  # noqa: E402
from ask.system1.ant_walker import PLACES, AntWalker  # noqa: E402
from ask.system1.route_walker import RouteWalker  # noqa: E402
from ask.system2.friston_games.colour_screen import OUTCOME, SYMBOL_OF, SYMBOLS, ColourScreen  # noqa: E402


def load_head(path, torch):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    nn = torch.nn
    head = nn.Sequential(nn.Linear(ck['in_dim'], 2048), nn.GELU(), nn.Linear(2048, ck['D']))
    head.load_state_dict({k: v.float() for k, v in ck['head'].items()})
    return head.cuda().eval()


def check(screen, test_infos, spaces=('z3', 'fast')):
    """Classify every symbol's screen at every test pose. Returns per space: accuracy, confusion, margin."""
    res = {}
    for sp in spaces:
        screen.space = sp
        screen.record(screen.rec_infos)
        conf = {s: {t: 0 for t in SYMBOLS} for s in SYMBOLS}
        margins = []
        for s in SYMBOLS:
            for i in test_infos:
                got, d = screen.read(screen.frames(s, i['pixels']), i)
                conf[s][got] += 1
                other = min(v for k, v in d.items() if k != s)
                margins.append(other / max(d[s], 1e-9))       # > 1: the true screen is nearer than any other
        n = len(SYMBOLS) * len(test_infos)
        res[sp] = dict(acc=round(sum(conf[s][s] for s in SYMBOLS) / n, 4), confusion=conf,
                       min_margin=round(float(np.min(margins)), 3), median_margin=round(float(np.median(margins)), 3))
        # how far apart the recorded screens are, relative to their spread (the place check of 8 Dec used the same)
        cen = {s: e.reshape(len(e), -1).mean(0) for s, e in screen.ex.items()}
        spread = np.mean([np.linalg.norm(e.reshape(len(e), -1) - cen[s], axis=1).mean() for s, e in screen.ex.items()])
        between = np.min([np.linalg.norm(cen[a] - cen[b]) for a in SYMBOLS for b in SYMBOLS if a < b])
        res[sp]['between_over_within'] = round(float(between / max(spread, 1e-9)), 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', default='known', choices=list(TMAZE))
    ap.add_argument('--trials', type=int, default=6)
    ap.add_argument('--game-seed', type=int, default=0)
    ap.add_argument('--budget', type=int, default=0)
    ap.add_argument('--tol', type=float, default=1.5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-checkpoints', action='store_true')
    ap.add_argument('--head', default=str(ROOT / 'checkpoints' / 'tmaze_colour' / 'fast_l3_D384_lam30.pt'))
    ap.add_argument('--space', default='fast', choices=['fast', 'z3'])
    ap.add_argument('--mode', default='auto', choices=['auto', 'static', 'flash'])
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--l3', default='hjepa', choices=['hjepa', 'fast'], help="walker's level-3 cost: H-JEPA's z3 or the fast head")
    ap.add_argument('--after-commit', type=int, default=-1, help='cue learning: stop this many trials after the commit')
    ap.add_argument('--commit-p', type=float, default=0.8,
                    help='commit = P(amber | food in A) and P(violet | food in B) from the cue counts both >= this')
    ap.add_argument('--cells', action='store_true', help='route System 2: a checkpoint at every maze cell on the way')
    ap.add_argument('--ckpt', default=None, help='another H-JEPA checkpoint for the walker (e.g. L3 retrained)')
    ap.add_argument('--resettle', action='store_true', help='after a failed walk, put the ant back settled at its nearest place')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    world_rng = np.random.default_rng(1000 + a.game_seed)
    agent_rng = np.random.default_rng(5000 + a.game_seed)
    log = []
    W = RouteWalker if a.cells else AntWalker
    w = W(seed=a.seed, budget=a.budget, tol=a.tol, log=log, checkpoints=not a.no_checkpoints, ckpt=a.ckpt)
    w.save_map(out / 'map.npz')
    try:
        head = load_head(a.head, w.torch)
        w.resettle_on_fail = a.resettle
        if a.l3 == 'fast':
            from ask.system1.fast_l3_cost import use_fast_l3
            use_fast_l3(w, load_head(a.head, w.torch))           # its own copy: the screen head stays untouched
        # ---- screen check: record at the map's 20 poses, test at 20 new settled poses
        rec_infos = [i for k in range(4) for i in w.ex[k]]          # the four places only
        test_infos = [w.loco.settled_info_from_xy(w.xy[k], render_pixels=True) for k in range(4) for _ in range(5)]
        screen = ColourScreen(w, head, mode='static')
        screen.rec_infos = rec_infos
        report = dict(static=check(screen, test_infos))
        mode = a.mode
        if mode == 'auto':
            mode = 'static' if report['static'][a.space]['acc'] == 1.0 else 'flash'
        if mode == 'flash' or a.mode == 'auto' and report['static'][a.space]['acc'] < 1.0:
            screen.mode = 'flash'
            report['flash'] = check(screen, test_infos)
        report['used'] = dict(mode=mode, space=a.space)
        (out / 'screen_check.json').write_text(json.dumps(report, indent=1))
        print('SCREEN CHECK', json.dumps({m: {s: {k: v for k, v in r.items() if k != 'confusion'} for s, r in x.items()}
                                          for m, x in report.items() if m != 'used'}), 'used', report['used'], flush=True)
        if a.check_only:
            return
        screen.mode, screen.space = mode, a.space
        screen.record(rec_infos)

        # ---- the game: tmaze.play_trial unchanged; its world_outcome now goes through the screen
        orig = tmaze.world_outcome
        seen = []

        def screen_outcome(place, ctx, rng, p_reward=0.98):
            true = orig(place, ctx, rng, p_reward)
            frames = screen.frames(SYMBOL_OF[true], w.world.infos['pixels'][0, -1])
            got, d = screen.read(frames, ColourScreen.info_now(w))
            seen.append(dict(place=PLACES[place], shown=SYMBOL_OF[true], read=got, ok=got == SYMBOL_OF[true],
                             d={k: round(v, 3) for k, v in d.items()}))
            if len(seen) <= 3 or not seen[-1]['ok']:
                np.save(out / f'screen_{len(seen):03d}_{SYMBOL_OF[true]}.npy', np.stack(frames))
            return OUTCOME[got]
        tmaze.world_outcome = screen_outcome

        w.place_at(0)
        agent = tmaze.build(rng=agent_rng, **TMAZE[a.cond])
        recs, commit_at = [], None
        for t in range(a.trials):
            if w.place != 0:
                w.walk(w.place, 0)
                log[-1]['return'] = True
                if w.place != 0:
                    w.place_at(0)
                    log[-1]['reset_to_H'] = True
            n0, s0 = len(log), len(seen)
            ctx = tmaze_ctx(a.cond, world_rng)
            r = tmaze.play_trial(agent, w, ctx, world_rng)
            r['trial'] = t + 1
            r['walks'] = list(range(n0, len(log)))
            r['screens'] = seen[s0:]
            if r.get('cue_counts'):                               # rows amber, violet; cols food in A, food in B
                (aa, ab), (va, vb) = r['cue_counts']
                r['p_amber_A'], r['p_violet_B'] = round(aa / (aa + va), 3), round(vb / (ab + vb), 3)
                if commit_at is None and min(r['p_amber_A'], r['p_violet_B']) >= a.commit_p:
                    commit_at = t + 1
                r['commit_at'] = commit_at
            recs.append(r)
            print(json.dumps({k: v for k, v in r.items() if k not in ('steps',)}), flush=True)
            summary = dict(trials=len(recs), food=float(np.mean([x['food'] for x in recs])),
                           cue_first=float(np.mean([x['cue_first'] for x in recs])),
                           arm_correct=float(np.mean([x['arm_correct'] for x in recs])),
                           screens_read_right=f"{sum(s['ok'] for s in seen)}/{len(seen)}", commit_at=commit_at)
            (out / 'trials.json').write_text(json.dumps(dict(game='tmaze', cond=a.cond, outcomes='colour screen', walker=w.name, resettle=a.resettle,
                                                             screen=report['used'], summary=summary, trials=recs), indent=1))
            (out / 'walks.json').write_text(json.dumps(log, indent=1))
            w.save_walks(out / 'walks.npz')
            if a.after_commit >= 0 and commit_at is not None and t + 1 >= commit_at + a.after_commit:
                break
        print('SUMMARY', json.dumps(summary), flush=True)
    finally:
        w.close()


if __name__ == '__main__':
    main()
