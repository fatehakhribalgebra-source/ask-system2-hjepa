"""One trial as a video: the ant's walks (frames every 5 env steps) and, on each arrival, the colour screen it saw.
python experiments/tmaze_colour/make_replay.py --run results/tmaze_colour/known_crashed_t5 --trial 1"""
import argparse, json, pathlib
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--trial', type=int, default=1)
ap.add_argument('--out', default=None); a = ap.parse_args()
run = pathlib.Path(a.run)
T = json.loads((run / 'trials.json').read_text()); W = json.loads((run / 'walks.json').read_text())
wz = np.load(run / 'walks.npz')
r = next(x for x in T['trials'] if x['trial'] == a.trial)
RGB = {'amber': (255, 176, 0), 'violet': (140, 40, 220), 'food': (30, 200, 60), 'nofood': (128, 128, 128)}
S = 6
def lab(img, text):
    im = Image.fromarray(np.kron(img, np.ones((S, S, 1), np.uint8))); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0)); d.text((6, 5), text, fill=(255, 255, 255)); return np.asarray(im)
frames = []
for k, wi in enumerate(r['walks']):
    w, sc = W[wi], r['screens'][k]
    fr = wz[f'walk{wi:03d}_frames']
    for i, f in enumerate(fr):
        frames.append(lab(f, f"trial {a.trial}  walk {w['src']} -> {w['dst']}  step {min(i*5, w['steps'])}"))
    shown = sc['shown']
    img = fr[-1] if shown == 'none' else np.broadcast_to(np.array(RGB[shown], np.uint8), fr[-1].shape)
    txt = f"arrived {sc['place']}: screen '{shown}' -> agent reads '{sc['read']}'"
    frames += [lab(np.ascontiguousarray(img), txt)] * 15
out = pathlib.Path(a.out or run / f'replay_trial{a.trial}.mp4')
imageio.mimsave(out, frames, fps=10, macro_block_size=1)
print(out, len(frames), 'frames')
