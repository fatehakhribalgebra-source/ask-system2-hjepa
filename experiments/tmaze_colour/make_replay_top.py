"""A full real trial (its walks + the return to H): ant camera (left) and top view of the maze with the real xy path
(right); on each arrival the colour screen and what the agent read.
python experiments/tmaze_colour/make_replay_top.py --run results/tmaze_colour/known --trial 2"""
import argparse, json, pathlib
import imageio.v2 as imageio
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MAZE = [[1,1,1,1,1,1,1,1],[1,0,0,1,1,0,0,1],[1,0,0,1,0,0,0,1],[1,1,0,0,0,1,1,1],
        [1,0,0,1,0,0,0,1],[1,0,1,0,0,1,0,1],[1,0,0,0,1,0,0,1],[1,1,1,1,1,1,1,1]]     # ogbench antmaze-medium
U, OFF = 4.0, 4.0
RGB = {'amber': (255, 176, 0), 'violet': (140, 40, 220), 'food': (30, 200, 60), 'nofood': (128, 128, 128)}

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--trial', type=int, default=2)
ap.add_argument('--out', default=None); a = ap.parse_args()
run = pathlib.Path(a.run)
T = json.loads((run / 'trials.json').read_text()); W = json.loads((run / 'walks.json').read_text())
wz, mp = np.load(run / 'walks.npz'), np.load(run / 'map.npz')
r = next(x for x in T['trials'] if x['trial'] == a.trial)
walks = list(r['walks'])
nxt = walks[-1] + 1
if nxt < len(W) and W[nxt].get('return'):
    walks.append(nxt)                                          # the walk back to H closes the trial
centres = {p: mp[f'{p}_centre'] for p in 'HCAB'}
ctx = 'food in A' if r['ctx'] == 0 else 'food in B'

fig = plt.figure(figsize=(9.6, 5.0), dpi=80)
axc, axt = fig.add_axes([0.02, 0.06, 0.44, 0.8]), fig.add_axes([0.52, 0.06, 0.46, 0.8])
title = fig.text(0.02, 0.93, '', fontsize=12, family='monospace')
frames, trail = [], []

def draw(cam, xy_hist, note, screen=None):
    axc.clear(); axt.clear()
    axc.imshow(cam if screen is None else np.broadcast_to(np.array(RGB[screen], np.uint8), cam.shape), interpolation='nearest')
    axc.set_xticks([]); axc.set_yticks([]); axc.set_title('what the ant sees (64 px)', fontsize=10)
    for i, row in enumerate(MAZE):
        for j, c in enumerate(row):
            if c:
                axt.add_patch(plt.Rectangle((j * U - OFF - U / 2, i * U - OFF - U / 2), U, U, color='#555'))
    for p, (x, y) in centres.items():
        axt.add_patch(plt.Circle((x, y), 1.5, fill=False, ls='--', color='#999'))
        axt.text(x, y, p, ha='center', va='center', fontsize=14, color='#777', weight='bold')
    for seg in xy_hist:
        if len(seg) > 1:
            s = np.array(seg); axt.plot(s[:, 0], s[:, 1], '-', color='#1f77b4', lw=2)
    cur = xy_hist[-1][-1]
    axt.plot(cur[0], cur[1], 'o', ms=12, color='#d62728' if screen is None else np.array(RGB[screen]) / 255, mec='k')
    axt.set_xlim(-OFF - U / 2, 7 * U - OFF + U / 2); axt.set_ylim(7 * U - OFF + U / 2, -OFF - U / 2)
    axt.set_aspect('equal'); axt.set_xticks([]); axt.set_yticks([]); axt.set_title('top view (real xy path)', fontsize=10)
    title.set_text(note)
    fig.canvas.draw()
    frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

si = 0
for wi in walks:
    w = W[wi]; fr = wz[f'walk{wi:03d}_frames']; path = wz[f'walk{wi:03d}_path']
    trail.append([])
    kind = 'return walk' if w.get('return') else 'System 2: go to ' + w['dst']
    for k in range(len(fr)):
        trail[-1].append(path[min(k, len(path) - 1)])
        draw(fr[k], trail, f"trial {a.trial} ({ctx})   {kind}   {w['src']} -> {w['dst']}   step {min(k * 5, w['steps'])}")
    if not w.get('return'):
        sc = r['screens'][si]; si += 1
        shown = None if sc['shown'] == 'none' else sc['shown']
        note = f"arrived {sc['place']}: screen '{sc['shown']}'  ->  agent reads '{sc['read']}'"
        for _ in range(20):
            draw(fr[-1], trail, f"trial {a.trial} ({ctx})   " + note, screen=shown)
out = pathlib.Path(a.out or run / f'replay_top_trial{a.trial}.mp4')
imageio.mimsave(out, frames, fps=10, macro_block_size=1)
print(out, len(frames), 'frames', [W[i]['src'] + '->' + W[i]['dst'] for i in walks])
