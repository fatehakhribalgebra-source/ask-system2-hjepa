# Copied from experiments/friston_games/build_replay_page.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Builds the replay page: what System 2 holds (the place map) and replays of the games with beliefs.

  python experiments/friston_games/build_replay_page.py --out docs/design/ant_games_replay.html

Reads results/friston_games/{ant_replay/*, replays_agents/*, R0*/**/summary.json}. Frames of each walk are packed into
one PNG strip (few data URIs); everything else is JSON inside the page (template: replay_template.html).
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import pathlib
import sys

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ask.system2.friston_games import three_ball  # noqa: E402

RES = ROOT / 'results' / 'friston_games'
PL = ('H', 'C', 'A', 'B')
IJ = {'H': (3, 4), 'C': (3, 2), 'A': (2, 5), 'B': (5, 4)}


def png_uri(arr, scale=1):
    im = Image.fromarray(np.asarray(arr, np.uint8))
    if scale != 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    b = io.BytesIO(); im.save(b, 'PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def strip(frames):
    return png_uri(np.concatenate(list(frames), axis=1))


def load_map(d):
    m = np.load(d / 'map.npz')
    centres = {p: m[f'{p}_centre'].tolist() for p in PL}
    # cell (i, j) -> xy is affine; fit it from the four place centres
    A = np.array([[IJ[p][1], IJ[p][0], 1] for p in PL], float)
    X = np.array([centres[p] for p in PL])
    coef, *_ = np.linalg.lstsq(A, X, rcond=None)                    # xy = [j, i, 1] @ coef
    out = dict(centres=centres, cell2xy=coef.tolist(),
               exemplars=strip(np.concatenate([m[f'{p}_frames'] for p in PL])),
               ex_xy={p: m[f'{p}_xy'].tolist() for p in PL})
    Z = {lv: np.concatenate([m[f'{p}_{lv}'] for p in PL]) for lv in ('embed_1', 'embed_2', 'embed_3') if f'H_{lv}' in m}
    pcs = {}
    for lv, z in Z.items():
        zc = z - z.mean(0)
        u, s, vt = np.linalg.svd(zc, full_matrices=False)
        xy2 = zc @ vt[:2].T
        n = len(z) // 4
        within = float(np.mean([np.linalg.norm(z[k*n:(k+1)*n] - z[k*n:(k+1)*n].mean(0), axis=1).mean() for k in range(4)]))
        cent = np.stack([z[k*n:(k+1)*n].mean(0) for k in range(4)])
        between = float(np.mean([np.linalg.norm(cent[a] - cent[b]) for a in range(4) for b in range(a + 1, 4)]))
        pcs[lv] = dict(pts=np.round(xy2, 3).tolist(), var=np.round(s[:2] ** 2 / (s ** 2).sum(), 3).tolist(),
                       within=round(within, 3), between=round(between, 3), dim=int(z.shape[1]))
    out['latents'] = pcs
    return out


def load_ant(d):
    if not (d / 'trials.json').exists():
        return None
    T = json.loads((d / 'trials.json').read_text())
    W = json.loads((d / 'walks.json').read_text())
    npz = np.load(d / 'walks.npz')
    for i, w in enumerate(W):
        if f'walk{i:03d}_frames' in npz:
            w['strip'] = strip(npz[f'walk{i:03d}_frames'])
            w['n'] = int(len(npz[f'walk{i:03d}_frames']))
            w['path'] = np.round(npz[f'walk{i:03d}_path'], 3).tolist()
            w['goal'] = png_uri(npz[f'walk{i:03d}_goal'])
    return dict(game=T['game'], cond=T['cond'], trials=T['trials'], walks=W)


def load_agent_game(path):
    d = json.loads(pathlib.Path(path).read_text())
    for t in d['trials']:                                            # long games: keep trial-level fields only
        t.pop('steps', None)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'design' / 'ant_games_replay.html'))
    a = ap.parse_args()
    data = dict(rules=[three_ball.rule_text(r) for r in three_ball.rules()],
                true_rule=three_ball.rules().index(three_ball.TRUE_RULE))
    ant = {}
    for name in ('tmaze_learn_soph', 'tmaze_dlearn90', 'threeball_learning', 'tmaze_known', 'threeball_full'):
        d = RES / 'ant_replay' / name
        if (d / 'map.npz').exists() and 'map' not in data:
            data['map'] = load_map(d)
        r = load_ant(d)
        if r:
            ant[name] = r
    data['ant'] = ant
    data['agents'] = {}
    for name, f in (('tmaze_learn_soph', 'R0/tmaze_learn_soph_p0/game22.json'),
                    ('tmaze_learn_std', 'R0/tmaze_learn_p0/game22.json'),
                    ('tmaze_dlearn90', 'R0/tmaze_dlearn90_p0/game00.json'),
                    ('threeball_full', 'replays_agents/threeball_full/game00.json')):
        p = RES / f
        if p.exists():
            data['agents'][name] = load_agent_game(p)
    summ = []
    for f in sorted(glob.glob(str(RES / 'R0*' / '*' / 'summary.json'))):
        s = json.loads(pathlib.Path(f).read_text())['summary']
        s['set'] = pathlib.Path(f).parent.parent.name
        summ.append(s)
    data['summaries'] = summ
    walk_tests = []
    for f in sorted(glob.glob(str(RES / 'R2_walk_test' / 'summary.json'))):
        walk_tests = json.loads(pathlib.Path(f).read_text())
    data['walk_test'] = walk_tests
    tpl = (pathlib.Path(__file__).parent / 'replay_template.html').read_text(encoding='utf-8')
    html = tpl.replace('/*DATA*/null', json.dumps(data, separators=(',', ':')).replace('</', '<\\/'))
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(html, encoding='utf-8')
    print(a.out, round(len(html) / 1e6, 2), 'MB')


if __name__ == '__main__':
    main()
