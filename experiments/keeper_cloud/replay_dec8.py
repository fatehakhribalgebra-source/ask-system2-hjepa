"""Replay of the 4-place PointMaze three-ball game in the 8 Dec deck layout (make_fast_replays.py):
what the model sees | top-down path with the 4 places | System 2's beliefs (ball colours, rules left, result).
python -m experiments.keeper_cloud.replay_dec8 RESULTS_DIR OUT.mp4 [--speed 4] [--title '...']
(env: MUJOCO_GL=egl TS_MUJOCO3=1 HJEPA_REPO=repo)
"""
import argparse
import json
import pathlib
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from experiments.keeper_cloud.replay_pm import H_BAR, font, to_px
from system2.friston_games.keeper import BALL_RGB, BALL_SYMBOLS
from system2.friston_games.three_ball import WHERE_TO_PLACE, decode

PL = ('H', 'C', 'A', 'B')
BG, INK, SOFT, ACC, ACC2 = (20, 24, 33), (236, 238, 242), (150, 160, 175), (242, 164, 72), (96, 165, 250)
GOOD, BAD = (110, 200, 130), (235, 110, 110)
COL = ((225, 80, 80), (90, 190, 110), (80, 130, 235))
CNAME = ('red', 'green', 'blue')
W, H, S = 1200, 440, 320
F, FB, FS = font(22), font(28), font(17)


def px(p, ox, oy):                                 # maze xy -> pixel in the 320 top-down panel at (ox, oy)
    x, y = to_px(*p)
    return ox + x * S / 448, oy + (y - H_BAR) * S / 448


def card(model_px, view, title, sub, centres, cols, go, trail, old, line, q, res, rules, done=None):
    im = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(im)
    d.text((24, 16), title, font=FB, fill=INK); d.text((W - 24, 16), sub, font=FS, fill=SOFT, anchor='ra')
    im.paste(Image.fromarray(model_px).resize((S, S), Image.NEAREST), (24, 70))
    d.text((24, 402), 'what the model sees', font=FS, fill=SOFT)
    ox, oy = 368, 70
    im.paste(Image.fromarray(view).resize((S, S), Image.BILINEAR), (ox, oy))
    d.rectangle([ox, oy, ox + S, oy + S], fill=None, outline=(58, 66, 82), width=2)
    for pts, c, wd in [(o, (120, 128, 140), 2) for o in old] + [(trail, ACC, 3)]:
        if len(pts) > 1:
            d.line([px(p, ox, oy) for p in pts], fill=c, width=wd)
    if trail:
        x, y = px(trail[-1], ox, oy); d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=INK)
    ball = {'A': cols[0], 'C': cols[1], 'B': cols[2]}
    for k, c in centres.items():
        x, y = px(c, ox, oy); col = ACC if k == go else (240, 240, 240)
        if k in ball:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=COL[ball[k]])
        d.ellipse([x - 15, y - 15, x + 15, y + 15], outline=col, width=3)
        d.text((x + 17, y - 22), k, font=FS, fill=col)
    d.text((ox, 402), 'top-down: places, balls (hidden from System 2), path', font=FS, fill=SOFT)
    x = 724
    if done:
        d.text((x, 70), done, font=FB, fill=INK)
    else:
        d.text((x, 70), line, font=FB, fill=ACC)
    d.text((x, 124), "System 2's belief: ball colours", font=FS, fill=SOFT)
    for k, (b, place) in enumerate((('left', 'A'), ('centre', 'C'), ('right', 'B'))):
        cx = x + 50 + k * 140
        p = np.asarray(q[k] if q is not None else [1 / 3] * 3)
        mix = tuple(int(v) for v in (p[:, None] * np.array(COL)).sum(0)) if p.max() > 0.5 else (60, 66, 80)
        d.ellipse([cx - 26, 152, cx + 26, 204], fill=mix)
        d.text((cx, 210), f'{b} ({place})', font=FS, fill=SOFT, anchor='ma')
        for j in range(3):
            d.rectangle([cx - 30, 238 + 14 * j, cx - 30 + int(60 * p[j]), 248 + 14 * j], fill=COL[j])
    d.text((x, 300), f'rules still possible: {rules[0]} of 81', font=F, fill=INK)
    d.text((x, 330), f'best rule log odds: {rules[1]:.1f} (commit at 16)', font=FS, fill=SOFT)
    if res:
        d.text((x, 362), res, font=FB, fill=GOOD if 'correct' in res else BAD)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('res'); ap.add_argument('out'); ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--fps', type=int, default=8); ap.add_argument('--hold', type=int, default=8)
    ap.add_argument('--title', default='Three balls')
    ap.add_argument('--scene', action='store_true', help='outcome is a ball drawn in the maze at the place (Dec 15), not a full-view colour')
    ap.add_argument('--shapes', action='store_true', help='with --scene: each colour drawn as its own shape (Dec 15)')
    ap.add_argument('--arm-shift', type=float, default=0.3)
    a = ap.parse_args()
    from experiments.pointmaze_ts.many_mazes import Sim, grid_of
    from experiments.pointmaze_ts.mazes import ORIGINAL
    Sm = Sim(); Sm.set_maze(grid_of(ORIGINAL))
    if a.scene:                                    # same drawing as the game (PMScreen scene mode)
        from experiments.pointmaze_ts.play_world import MID
        from system2.friston_games.pointmaze_walker import PLACE_CELL, SCREEN_RGB
        from system2.friston_games.scene_objects import fit_pixel_map, draw_outcome
        walls = grid_of(ORIGINAL); A_ = fit_pixel_map(Sm.image, np.argwhere(~np.asarray(walls)) + MID); cell = float(np.linalg.norm(A_[0]))
        pxy = {k: np.array(c, float) + MID for k, c in PLACE_CELL.items()}
        pxy[2] = pxy[2] + a.arm_shift; pxy[3] = pxy[3] + np.array([a.arm_shift, -a.arm_shift])

        def scene(here, sym):
            k = min(pxy, key=lambda j: float(np.abs(here - pxy[j]).max()))
            on, off = Sm.image(here, True), Sm.image(here, False); bm = np.abs(on.astype(int) - off.astype(int)).sum(-1) > 30
            im = draw_outcome(off, sym, SCREEN_RGB[sym], np.r_[pxy[k], 1] @ A_, cell, 'shapes' if a.shapes else 'scene'); im[bm] = on[bm]; return im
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
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                           '-r', str(a.fps * a.speed), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26', a.out],
                          stdin=subprocess.PIPE)
    n = [0]

    def put(f, k=1):
        for _ in range(k): ff.stdin.write(f.tobytes())
        n[0] += k

    wi, rules, q = 0, (81, 0.0), None
    for tr in trials:
        t, cols, own = tr['trial'], tr['cols'], set(tr['walks'])
        title, sub = f'{a.title} · trial {t}', 'rule hidden from System 2'
        old = []

        def walk(k, go, line):
            trail = []
            for lg in walk_legs[k]:
                for tk in lg['ticks']:
                    trail.append(xy[tk]); img = Sm.image(xy[tk])
                    put(card(img, img, title, sub, centres, cols, go, trail, old, line, q, None, rules))
            return trail
        while wi < len(log) and wi not in own:
            old.append(walk(wi, 'H', 'walk back to H')); wi += 1
        place, c, i, q = 0, 0, 0, None
        for st in tr['steps']:
            w2, touch = decode(st['u'], True)
            dst = WHERE_TO_PLACE[w2]
            line = f'go to {PL[dst]}' + (', touch the ball' if touch else ', look') if dst else 'go to H'
            if dst != place and wi < len(log):
                old.append(walk(wi, PL[dst], line)); wi += 1
            place = st['arrived']
            here = xy[walk_legs[wi - 1][-1]['ticks'][-1]] if wi else centres['H']
            img = Sm.image(here)
            vis = BALL_SYMBOLS[st.get('vis_true', st['vis'])]
            scr = img if vis == 'none' else (scene(here, vis) if a.scene else np.broadcast_to(np.array(BALL_RGB[vis], np.uint8), img.shape).copy())
            q = st.get('q_cols', q)
            put(card(scr, img, title, sub, centres, cols, PL[place], (), old, f'arrived at {PL[place]}: sees {BALL_SYMBOLS[st["vis"]]}', q, None, rules), a.hold)
            if st['choice']:
                ok = st.get('fb_true', st['fb']) == 1
                c += ok; i += not ok
                fb = (scene(here, 'white') if a.scene else np.full_like(img, 255)) if ok else img
                res = f'touched {CNAME[st["choice"] - 1]}: ' + ((('correct (white star)' if a.shapes else 'correct (white ball)') if a.scene else 'correct (white)') if ok else 'wrong')
                put(card(fb, img, title, sub, centres, cols, PL[place], (), old, f'at {PL[place]}', q, res, rules), a.hold)
        committed = tr.get('log_odds') is None or tr['log_odds'] >= 16
        rules = (tr.get('n_plausible', 1), tr['log_odds'] if tr.get('log_odds') is not None else rules[1])
        done = f'trial {t} done: {c} right, {i} wrong' + ('  · committed' if committed else '')
        put(card(img, img, title, sub, centres, cols, None, (), old, '', q, None, rules, done=done), 2 * a.hold)
    ff.stdin.close(); ff.wait()
    print(json.dumps(dict(frames=n[0], seconds=round(n[0] / (a.fps * a.speed), 1), out=a.out)))


if __name__ == '__main__':
    main()
