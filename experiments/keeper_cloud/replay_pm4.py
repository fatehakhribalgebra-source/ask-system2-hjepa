"""Replay of the 4-place PointMaze three-ball game (edge actions, latent arrival, level 1 only).
Left: the watcher's top-down view with the 4 places, the balls (hidden from the agent) and the path walked so far.
Right: exactly what the model sees at that moment: the maze picture, or the full-frame colour screen when one is shown.
python -m experiments.keeper_cloud.replay_pm4 RESULTS_DIR OUT.mp4 [--speed 4]   (env: MUJOCO_GL=egl TS_MUJOCO3=1 HJEPA_REPO=repo)
"""
import argparse
import json
import pathlib
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from experiments.keeper_cloud.replay_pm import font, to_px
from system2.friston_games.keeper import BALL_RGB, BALL_SYMBOLS
from system2.friston_games.three_ball import WHERE_TO_PLACE, decode

PLACES = ('H', 'C', 'A', 'B')
COLS = ('red', 'green', 'blue')
RGB = {**BALL_RGB, 'white': (255, 255, 255)}
W, BAR = 448, 100
F1, F2 = font(17), font(14)


def frame(view, model_px, lines, centres, cols, trail=(), old=()):
    im = Image.new('RGB', (2 * W + 12, W + BAR), (18, 18, 22))
    im.paste(Image.fromarray(view).resize((W, W), Image.NEAREST), (0, BAR))
    im.paste(Image.fromarray(model_px).resize((W, W), Image.NEAREST), (W + 12, BAR))
    d = ImageDraw.Draw(im)
    for pts, col, wd in ((old, (150, 150, 150), 2), (trail, (255, 200, 0), 3)):
        if len(pts) > 1:
            d.line([to_px(*p) for p in pts], fill=col, width=wd)
    ball = {'H': None, 'A': COLS[cols[0]], 'C': COLS[cols[1]], 'B': COLS[cols[2]]}
    for k, (cx, cy) in centres.items():
        x, y = to_px(cx, cy); r = 21
        if ball[k]:
            d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=BALL_RGB[ball[k]], outline=(255, 255, 255), width=2)
        d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 255, 255), width=2)
        d.text((x - r - 2, y - r - 16), k, fill=(255, 255, 255), font=F1)
    for k, (txt, big) in enumerate(lines):
        d.text((10, 6 + 22 * k), txt, fill=(235, 235, 235), font=F1 if big else F2)
    d.text((W + 20, BAR - 20), 'what the model sees', fill=(180, 180, 180), font=F2)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('res'); ap.add_argument('out'); ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--fps', type=int, default=8); ap.add_argument('--hold', type=int, default=8)
    a = ap.parse_args()
    from experiments.pointmaze_ts.many_mazes import Sim, grid_of
    from experiments.pointmaze_ts.mazes import ORIGINAL
    S = Sim(); S.set_maze(grid_of(ORIGINAL))
    r = pathlib.Path(a.res)
    trials = json.loads((r / 'trials.json').read_text())['trials']
    log = json.loads((r / 'walks.json').read_text())
    legs = json.loads((r / 'legs.json').read_text())
    xy = np.load(r / 'keeper_ticks.npz')['xy']
    m = np.load(r / 'map.npz')
    centres = {k: m[f'{k}_centre'] for k in ('H', 'A', 'C', 'B')}
    li, walk_legs = 0, []
    for w in log:
        walk_legs.append(legs[li:li + len(w['legs'])]); li += len(w['legs'])
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{2 * W + 12}x{W + BAR}',
                           '-r', str(a.fps * a.speed), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26', a.out],
                          stdin=subprocess.PIPE)
    n = [0]

    def put(f, k=1):
        for _ in range(k): ff.stdin.write(f.tobytes())
        n[0] += k

    def walk(wi, head, cols, old):
        trail = []
        for lg in walk_legs[wi]:
            for k in lg['ticks']:
                trail.append(xy[k]); img = S.image(xy[k])
                kind = {'on_time': 'arrived (latent in kernel, ball really there)', 'late': 'arrived late',
                        'false': 'thought it arrived, ball not there', 'missed': 'never arrived (cap)',
                        'missed_passed': 'passed it without noticing (cap)'}.get(lg.get('arrival'), '')
                put(frame(img, img, head + [(f'edge action u {lg.get("edge", "")}: level 1 steers to z + u    leg {lg["steps"]} steps: {kind}', False)],
                          centres, cols, trail, old))
        return trail

    wi, tot_c, tot_i = 0, 0, 0
    for tr in trials:
        t, cols, own = tr['trial'], tr['cols'], set(tr['walks'])
        old = []
        while wi < len(log) and wi not in own:                          # walk back to H before the trial
            walk(wi, [(f'Trial {t}: walking back to H', True)], cols, old); wi += 1
        place, c, i = 0, 0, 0
        for s_k, st in enumerate(tr['steps']):
            w2, touch = decode(st['u'], True)
            dst = WHERE_TO_PLACE[w2]
            head = [(f'Trial {t}   move {s_k + 1}   right {c}, wrong {i}   (game {tot_c + c} right, {tot_i + i} wrong)', True),
                    (f'System 2 chose: go to {PLACES[dst]}' + (', touch' if touch else ', look only'), False)]
            if dst != place and wi < len(log):
                old += walk(wi, head, cols, old); wi += 1
            place = st['arrived']
            here = xy[walk_legs[wi - 1][-1]['ticks'][-1]] if wi else centres['H']
            img = S.image(here)
            vis = BALL_SYMBOLS[st.get('vis_true', st['vis'])]
            scr = img if vis == 'none' else np.broadcast_to(np.array(RGB[vis], np.uint8), img.shape).copy()
            put(frame(img, scr, head + [(f'stopped at {PLACES[place]}: world shows {vis}, System 2 read {BALL_SYMBOLS[st["vis"]]}', False)],
                      centres, cols, (), old), a.hold)
            if st['choice']:
                ok = st.get('fb_true', st['fb']) == 1
                c += ok; i += not ok
                fb = np.broadcast_to(np.array(RGB['white'], np.uint8), img.shape).copy() if ok else img
                put(frame(img, fb, [(f'Trial {t}   move {s_k + 1}   right {c}, wrong {i}', True),
                                    (f'touched the {COLS[st["choice"] - 1]} ball: ' + ('CORRECT (white screen)' if ok else 'wrong (no white)'), False),
                                    (f'System 2 read {"white" if st["fb"] == 1 else "no white"}', False)], centres, cols, (), old), a.hold)
        tot_c += c; tot_i += i
        put(frame(img, img, [(f'Trial {t} done: {c} right, {i} wrong', True),
                             ('committed to a rule' if tr.get('commit') is not None else f'plausible rules {tr.get("n_plausible")}', False)],
                  centres, cols, (), old), 2 * a.hold)
    ff.stdin.close(); ff.wait()
    print(json.dumps(dict(frames=n[0], seconds=round(n[0] / (a.fps * a.speed), 1), out=a.out)))


if __name__ == '__main__':
    main()
