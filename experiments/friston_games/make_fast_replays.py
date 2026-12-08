"""Fast replays (animated WebP) of the ant games for slides: ant camera | top-down path | System 2's belief.

  python experiments/friston_games/make_fast_replays.py
Writes docs/design/deck_assets/{tmaze_learning,threeball_learning}.webp
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / 'results' / 'friston_games' / 'ant_replay'
OUT = ROOT / 'docs' / 'design' / 'deck_assets'
PL = ('H', 'C', 'A', 'B')
IJ = {'H': (3, 4), 'C': (3, 2), 'A': (2, 5), 'B': (5, 4)}
MAZE = [[1, 1, 1, 1, 1, 1, 1, 1], [1, 0, 0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 0, 0, 0, 1], [1, 1, 0, 0, 0, 1, 1, 1],
        [1, 0, 0, 1, 0, 0, 0, 1], [1, 0, 1, 0, 0, 1, 0, 1], [1, 0, 0, 0, 1, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1]]
BG, INK, SOFT, ACC, ACC2, WALL = (20, 24, 33), (236, 238, 242), (150, 160, 175), (242, 164, 72), (96, 165, 250), (58, 66, 82)
GOOD, BAD = (110, 200, 130), (235, 110, 110)
W, H = 1200, 440
CELL = 46
F = lambda s: ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', s)
FB = lambda s: ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', s)


def cell2xy_fit(d):
    m = np.load(d / 'map.npz')
    A = np.array([[IJ[p][1], IJ[p][0], 1] for p in PL], float)
    X = np.array([m[f'{p}_centre'] for p in PL])
    coef, *_ = np.linalg.lstsq(A, X, rcond=None)
    inv = np.linalg.pinv(np.c_[X, np.ones(4)]) @ A[:, :2]          # xy -> (j, i)
    return inv


def to_px(xy, inv, ox, oy):
    j, i = np.r_[xy, 1.0] @ inv
    return ox + (j + 0.5) * CELL, oy + (i + 0.5) * CELL


def draw_maze(dr, ox, oy, inv, labels):
    for i, row in enumerate(MAZE):
        for j, v in enumerate(row):
            x, y = ox + j * CELL, oy + i * CELL
            dr.rectangle([x, y, x + CELL - 1, y + CELL - 1], fill=WALL if v else (32, 38, 50))
    for p, (i, j) in IJ.items():
        cx, cy = ox + (j + 0.5) * CELL, oy + (i + 0.5) * CELL
        col = labels.get(p, SOFT)
        dr.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], outline=col, width=3)
        dr.text((cx, cy), p, font=FB(16), fill=col, anchor='mm')


def bar(dr, x, y, w, label, p, col):
    dr.text((x, y), label, font=F(22), fill=INK)
    dr.rectangle([x + 150, y + 6, x + 150 + w, y + 28], fill=(40, 46, 60))
    dr.rectangle([x + 150, y + 6, x + 150 + int(w * p), y + 28], fill=col)
    dr.text((x + 160 + w, y), f'{p * 100:.0f} %', font=F(22), fill=INK)


class Film:
    def __init__(self):
        self.frames = []

    def add(self, im, n=1):
        self.frames += [im] * n

    def save(self, path, ms=40):
        OUT.mkdir(parents=True, exist_ok=True)
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:], duration=ms, loop=0, quality=62,
                            method=4)
        print(path, len(self.frames), f'{path.stat().st_size / 1e6:.1f} MB')


def canvas(cam, title, sub):
    im = Image.new('RGB', (W, H), BG)
    dr = ImageDraw.Draw(im)
    im.paste(Image.fromarray(cam).resize((320, 320), Image.NEAREST), (24, 84))
    dr.text((24, 16), title, font=FB(30), fill=INK)
    dr.text((24, 410), 'ant camera (what H-JEPA sees)', font=F(18), fill=SOFT, anchor='lm')
    dr.text((W - 24, 16), sub, font=F(22), fill=SOFT, anchor='ra')
    return im, dr


def tmaze(trials=range(1, 11), step=2):
    d = RES / 'tmaze_learn_soph'
    T = json.loads((d / 'trials.json').read_text())['trials']
    Wk = json.loads((d / 'walks.json').read_text())
    z = np.load(d / 'walks.npz')
    inv = cell2xy_fit(d)
    film = Film()
    ox, oy = 372, 64
    q = [0.5, 0.5]
    for t in T:
        if t['trial'] not in trials:
            q = t['q_ctx']; continue
        food = 'A' if t['ctx'] == 0 else 'B'
        wi = iter(t['walks'])
        where = 0
        cue_seen = None
        for s in t['steps']:
            frames, path = np.zeros((1, 64, 64, 3), np.uint8), np.zeros((1, 2))
            if s['go'] != where:
                k = next(wi)
                frames, path = z[f'walk{k:03d}_frames'], z[f'walk{k:03d}_path']
            dst = PL[s['go']]
            for f in list(range(0, len(frames), step)) + [len(frames) - 1]:
                im, dr = canvas(frames[f], f'T-maze · trial {t["trial"]}', f'food is in {food} (hidden from System 2)')
                draw_maze(dr, ox, oy, inv, {dst: ACC})
                pts = [to_px(p, inv, ox, oy) for p in path[:max(1, f * len(path) // len(frames) + 1)]]
                if len(pts) > 1:
                    dr.line(pts, fill=ACC, width=3)
                x, y = pts[-1]; dr.ellipse([x - 7, y - 7, x + 7, y + 7], fill=INK)
                _panel(dr, q, f'System 2: go to {dst}', cue_seen, None)
                film.add(im)
            o_cue, o_rew = s['o']
            if o_cue:
                cue_seen = o_cue
            q = s['q_ctx']
            res = None if not o_rew else ('food!' if o_rew == 1 else 'no food')
            im, dr = canvas(frames[-1], f'T-maze · trial {t["trial"]}', f'food is in {food} (hidden from System 2)')
            draw_maze(dr, ox, oy, inv, {PL[s['arrived']]: GOOD if res == 'food!' else (BAD if res else ACC2)})
            _panel(dr, q, f'arrived at {PL[s["arrived"]]}', cue_seen, res)
            film.add(im, 18)
            where = s['arrived']
        cc = t['cue_counts']
        im, dr = canvas(frames[-1], f'T-maze · trial {t["trial"]} done', f'food is in {food}')
        draw_maze(dr, ox, oy, inv, {})
        dr.text((780, 90), 'What it learned so far', font=FB(26), fill=INK)
        dr.text((780, 140), f'cue 1 → A : B counts  {cc[0][0]:.0f} : {cc[0][1]:.0f}', font=F(24), fill=INK)
        dr.text((780, 180), f'cue 2 → A : B counts  {cc[1][0]:.0f} : {cc[1][1]:.0f}', font=F(24), fill=INK)
        dr.text((780, 230), 'food ' + ('found' if t['food'] else 'missed'), font=FB(26), fill=GOOD if t['food'] else BAD)
        film.add(im, 30)
    film.save(OUT / 'tmaze_learning.webp')


def _panel(dr, q, line, cue, res):
    x = 780
    dr.text((x, 84), line, font=FB(26), fill=ACC)
    dr.text((x, 140), 'belief: where is the food?', font=F(22), fill=SOFT)
    bar(dr, x, 175, 200, 'food in A', q[0], ACC2)
    bar(dr, x, 215, 200, 'food in B', q[1], ACC2)
    dr.text((x, 275), f'cue seen: {cue}' if cue else 'cue not seen yet', font=F(22), fill=INK)
    if res:
        dr.text((x, 320), res, font=FB(30), fill=GOOD if res == 'food!' else BAD)


COL = {0: (225, 80, 80), 1: (90, 190, 110), 2: (80, 130, 235)}
CNAME = ('red', 'green', 'blue')
BALL_PLACE = {'left': 'A', 'centre': 'C', 'right': 'B'}


def threeball(trials=range(1, 4), step=3):
    d = RES / 'threeball_learning'
    T = json.loads((d / 'trials.json').read_text())['trials']
    z = np.load(d / 'walks.npz')
    inv = cell2xy_fit(d)
    film = Film()
    ox, oy = 372, 64
    for t in T:
        if t['trial'] not in trials:
            continue
        wi = iter(t['walks'])
        where, seen = 0, {}
        for s in t['steps']:
            frames, path = np.zeros((1, 64, 64, 3), np.uint8), np.zeros((1, 2))
            if s['arrived'] != where or s['look'] != 'start' and BALL_PLACE[s['look']] != PL[where]:
                try:
                    k = next(wi); frames, path = z[f'walk{k:03d}_frames'], z[f'walk{k:03d}_path']
                except StopIteration:
                    pass
            dst = 'H' if s['look'] == 'start' else BALL_PLACE[s['look']]
            for f in list(range(0, len(frames), step)) + [len(frames) - 1]:
                im, dr = canvas(frames[f], f'Three balls · trial {t["trial"]}', 'rule hidden from System 2')
                draw_maze(dr, ox, oy, inv, {dst: ACC})
                pts = [to_px(p, inv, ox, oy) for p in path[:max(1, f * len(path) // len(frames) + 1)]]
                if len(pts) > 1:
                    dr.line(pts, fill=ACC, width=3)
                x, y = pts[-1]; dr.ellipse([x - 7, y - 7, x + 7, y + 7], fill=INK)
                _balls(dr, seen, f'look at the {s["look"]} ball' if s['look'] != 'start' else 'go back to start', None, t)
                film.add(im)
            if s['look'] != 'start' and s['vis']:
                seen[s['look']] = s['vis'] - 1
            res = None if not s['fb'] else (f'says {CNAME[s["choice"] - 1]}: ' + ('correct' if s['fb'] == 1 else 'wrong'))
            im, dr = canvas(frames[-1], f'Three balls · trial {t["trial"]}', 'rule hidden from System 2')
            draw_maze(dr, ox, oy, inv, {PL[s['arrived']]: ACC2})
            _balls(dr, seen, f'arrived at {PL[s["arrived"]]}', res, t)
            film.add(im, 16)
            where = s['arrived']
        im, dr = canvas(frames[-1], f'Three balls · trial {t["trial"]} done', 'rule hidden from System 2')
        draw_maze(dr, ox, oy, inv, {})
        dr.text((780, 90), 'Rules still possible', font=FB(26), fill=INK)
        dr.text((780, 135), f'{t["n_plausible"]} of 81', font=FB(54), fill=ACC)
        film.add(im, 36)
    film.save(OUT / 'threeball_learning.webp')


def _balls(dr, seen, line, res, t):
    x = 780
    dr.text((x, 84), line, font=FB(26), fill=ACC)
    dr.text((x, 140), 'ball colours it has seen', font=F(22), fill=SOFT)
    for k, b in enumerate(('left', 'centre', 'right')):
        cx = x + 40 + k * 110
        c = COL[seen[b]] if b in seen else (60, 66, 80)
        dr.ellipse([cx - 26, 180, cx + 26, 232], fill=c)
        dr.text((cx, 250), b, font=F(20), fill=SOFT, anchor='ma')
    if res:
        dr.text((x, 300), res, font=FB(28), fill=GOOD if 'correct' in res else BAD)


def pointmaze(src, name, speed=2):
    import imageio.v2 as iio
    r = iio.get_reader(str(src))
    fr = [Image.fromarray(f) for k, f in enumerate(r) if k % speed == 0]
    film = Film(); film.frames = fr
    film.save(OUT / name, ms=40)


if __name__ == '__main__':
    tmaze()
    threeball()
    pm = ROOT / 'results' / 'pointmaze_ts' / 's2' / 'replays_fastmap'
    for t in ('task18', 'task34'):
        pointmaze(pm / f'{t}_ok_ok_ok.mp4', f'pointmaze_{t}.webp')
