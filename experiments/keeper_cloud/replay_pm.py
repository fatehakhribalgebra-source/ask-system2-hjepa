"""Replay video of the PointMaze Keeper three-ball game, re-rendered from the saved ticks (ball position at every model step).
Each frame is the top-down view the JEPA saw; arrival and feedback screens are shown as the full-frame colour System 2 read.
Overlay: trial, move, leg, who drove the leg (System 1 levels or the Dijkstra place graph), the choice and the outcome.
python -m experiments.keeper_cloud.replay_pm RESULTS_DIR OUT.mp4 [--speed 3]   (env: MUJOCO_GL=egl TS_MUJOCO3=1 HJEPA_REPO=repo)
"""
import argparse
import json
import pathlib
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from system2.friston_games.keeper import BALL_RGB, BALL_SYMBOLS
from system2.friston_games.three_ball import WHERE_TO_PLACE, decode

PLACES = ('H', 'C', 'A', 'B')
COLS = ('red', 'green', 'blue')
DRIVER = {'l3': 'System 1: level 2 + level 1', 'l1': 'System 1: level 1', 'dijkstra': 'Dijkstra place graph',
          'dijkstra+l3': 'Dijkstra, then level 2 + 1', 'dijkstra+l1': 'Dijkstra, then level 1'}
W, H_BAR = 448, 96


def font(n):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf'):
        if pathlib.Path(p).exists():
            return ImageFont.truetype(p, n)
    return ImageFont.load_default()


F1, F2 = font(17), font(14)


PLACE_XY = {'H': (3, 3), 'C': (6, 3), 'A': (1, 1), 'B': (1, 6)}           # cells; centre = cell - 0.2


def to_px(x, y):
    """maze coordinates -> pixel (col, row) in the 448 view (fitted on rendered ball positions, error < 0.4 px at 224)"""
    return 2 * (21.245 * x + 51.89), H_BAR + 2 * (21.275 * y + 51.88)


def card(img, lines, tag=None, cols=None):
    """cols: ball colours (A, C, B) -> mark the four places on the maze view"""
    im = Image.new('RGB', (W, W + H_BAR), (18, 18, 22))
    im.paste(Image.fromarray(img).resize((W, W), Image.NEAREST), (0, H_BAR))
    d = ImageDraw.Draw(im)
    if cols is not None:
        ball = {'H': None, 'A': COLS[cols[0]], 'C': COLS[cols[1]], 'B': COLS[cols[2]]}
        for k, (cx, cy) in PLACE_XY.items():
            x, y = to_px(cx - 0.2, cy - 0.2); r = 21
            if ball[k]:
                d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=BALL_RGB[ball[k]], outline=(255, 255, 255), width=2)
            d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 255, 255), width=2)
            d.text((x - r - 2, y - r - 16), k, fill=(255, 255, 255), font=F1)
    for k, (txt, big) in enumerate(lines):
        d.text((10, 6 + 22 * k), txt, fill=(235, 235, 235), font=F1 if big else F2)
    if tag:
        d.rounded_rectangle((W - 150, H_BAR + 8, W - 8, H_BAR + 36), 6, fill=(0, 0, 0))
        d.text((W - 142, H_BAR + 13), tag, fill=(255, 255, 255), font=F2)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('res'); ap.add_argument('out'); ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--fb-colour', default='green'); ap.add_argument('--fps', type=int, default=8); ap.add_argument('--hold', type=int, default=8)
    a = ap.parse_args()
    from experiments.pointmaze_ts.many_mazes import Sim, grid_of
    from experiments.pointmaze_ts.mazes import ORIGINAL
    from experiments.pointmaze_ts.play_world import MID
    S = Sim(); S.set_maze(grid_of(ORIGINAL))
    r = pathlib.Path(a.res)
    trials = json.loads((r / 'trials.json').read_text())['trials']
    log = json.loads((r / 'walks.json').read_text())
    legs = json.loads((r / 'legs.json').read_text())
    xy = np.load(r / 'keeper_ticks.npz')['xy']
    centre = {k: np.array(c, float) + MID for k, c in {0: (3, 3), 1: (6, 3), 2: (1, 1), 3: (1, 6)}.items()}

    # walks in log order own consecutive legs
    li, walk_legs = 0, []
    for w in log:
        walk_legs.append(legs[li:li + len(w['legs'])]); li += len(w['legs'])

    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{W + H_BAR}',
                           '-r', str(a.fps * a.speed), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26', a.out],
                          stdin=subprocess.PIPE)
    put = lambda f, n=1: [ff.stdin.write(f.tobytes()) for _ in range(n)]
    n_frames, tot_c, tot_i = 0, 0, 0
    wi = 0
    for tr in trials:
        t = tr['trial']; cols = tr['cols']; own = set(tr['walks'])
        while wi < len(log) and wi not in own:                       # return walk to H before this trial
            for lg in walk_legs[wi]:
                for k in lg['ticks']:
                    put(card(S.image(xy[k]), [(f'Trial {t}: walking back to H', True),
                                              (f'leg to {lg["to"]}   {DRIVER.get(lg["planner"], lg["planner"])}', False),
                                              (f'balls: A {COLS[cols[0]]}, C {COLS[cols[1]]}, B {COLS[cols[2]]} (hidden from the agent)', False)], cols=cols)); n_frames += 1
            wi += 1
        place, c, i = 0, 0, 0
        for s_k, st in enumerate(tr['steps']):
            w2, touch = decode(st['u'], True)
            where = WHERE_TO_PLACE[w2]                                 # game's where (start, left, centre, right) -> place
            head = f'Trial {t}   move {s_k + 1}   right {c}, wrong {i}'
            if where != place and wi < len(log):
                for lg in walk_legs[wi]:
                    drv = DRIVER.get(lg['planner'], lg['planner'])
                    for k in lg['ticks']:
                        put(card(S.image(xy[k]), [(head, True), (f'go to {PLACES[where]}: leg to {lg["to"]}   {drv}', False),
                                                  (f'leg {"reached" if lg["reached"] else "not reached"} in {lg["steps"]} steps;  game so far {tot_c + c} right, {tot_i + i} wrong', False)],
                                 tag='DIJKSTRA' if 'dijkstra' in lg['planner'] else None, cols=cols)); n_frames += 1
                wi += 1
            place = st['arrived']
            vis = BALL_SYMBOLS[st.get('vis_true', st['vis'])]
            base = S.image(centre[place])
            scr = base if vis == 'none' else np.broadcast_to(np.array(BALL_RGB[vis], np.uint8), base.shape).copy()
            put(card(scr, [(head, True), (f'at {PLACES[place]}: screen shows {vis}; System 2 read {BALL_SYMBOLS[st["vis"]]}', False),
                           ('choice: touch the ball' if touch else 'choice: look only', False)], cols=cols if vis == 'none' else None), a.hold); n_frames += a.hold
            if st['choice']:
                ok = st.get('fb_true', st['fb']) == 1
                c += ok; i += not ok
                g = np.broadcast_to(np.array({**BALL_RGB, 'white': (255, 255, 255)}[a.fb_colour], np.uint8), base.shape).copy() if ok else base
                put(card(g, [(f'Trial {t}   move {s_k + 1}   right {c}, wrong {i}', True),
                             (f'touched the {COLS[st["choice"] - 1]} ball: {f"CORRECT ({a.fb_colour} screen)" if ok else f"wrong (no {a.fb_colour})"}', False),
                             (f'System 2 log odds at the end of this trial: {tr.get("log_odds")}', False)], cols=None if ok else cols), a.hold); n_frames += a.hold
        tot_c += c; tot_i += i
        put(card(S.image(centre[place]), [(f'Trial {t} done: {c} right, {i} wrong', True),
                                          (f'legs reached {tr["legs"]["reached"]}/{tr["legs"]["n"]}, Dijkstra legs {tr["legs"]["dijkstra"]}', False),
                                          ('committed to a rule' if tr.get('commit') is not None else f'plausible rules {tr.get("n_plausible")}', False)], cols=cols),
            a.hold * 2); n_frames += a.hold * 2
    ff.stdin.close(); ff.wait()
    print(json.dumps(dict(frames=n_frames, seconds=round(n_frames / (a.fps * a.speed), 1), out=a.out)))


if __name__ == '__main__':
    main()
