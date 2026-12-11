"""One walk of a walk test (walk_fast.py): ant camera (left) and top view with the real xy path (right).
python experiments/tmaze_colour/make_walk_replay.py --run results/tmaze_colour/walks_fast --walk median"""
import argparse, json, pathlib
import imageio.v2 as imageio
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
MAZE = [[1,1,1,1,1,1,1,1],[1,0,0,1,1,0,0,1],[1,0,0,1,0,0,0,1],[1,1,0,0,0,1,1,1],
        [1,0,0,1,0,0,0,1],[1,0,1,0,0,1,0,1],[1,0,0,0,1,0,0,1],[1,1,1,1,1,1,1,1]]     # ogbench antmaze-medium
U, OFF = 4.0, 4.0

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--walk', default='median')
ap.add_argument('--out', default=None); a = ap.parse_args()
run = pathlib.Path(a.run); d = json.loads((run / 'walks.json').read_text()); W = d['walks']
wz, mp = np.load(run / 'walks.npz'), np.load(run / 'map.npz')
if a.walk == 'all':
    wis = list(range(len(W)))
elif a.walk == 'median':
    med = float(np.median([w['steps'] for w in W if w['reached']]))
    wis = [int(np.argmin([abs(w['steps'] - med) if w['reached'] else 1e9 for w in W]))]
else:
    wis = [int(a.walk)]
label = {'fast': 'L3 planned in the SVReg fast head', 'hjepa': "H-JEPA's own L3", 'l3svreg': 'L3 retrained with SVReg (step 6000)'}.get(d['l3'], d['l3'])
centres = {p: mp[f'{p}_centre'] for p in 'HCAB'}
fig = plt.figure(figsize=(9.6, 5.0), dpi=80)
axc, axt = fig.add_axes([0.02, 0.06, 0.44, 0.78]), fig.add_axes([0.52, 0.06, 0.46, 0.78])
t1, t2 = fig.text(0.02, 0.94, '', fontsize=12, family='monospace'), fig.text(0.02, 0.895, '', fontsize=10, family='monospace')
frames, done = [], []
for wi in wis:
  w = W[wi]; fr = wz[f'walk{wi:03d}_frames']; path = wz[f'walk{wi:03d}_path']
  for k in range(len(fr)):
      axc.clear(); axt.clear()
      axc.imshow(fr[k], interpolation='nearest'); axc.set_xticks([]); axc.set_yticks([]); axc.set_title('what the ant sees (64 px)', fontsize=10)
      for i, row in enumerate(MAZE):
          for j, c in enumerate(row):
              if c: axt.add_patch(plt.Rectangle((j * U - OFF - U / 2, i * U - OFF - U / 2), U, U, color='#555'))
      for p, (x, y) in centres.items():
          axt.add_patch(plt.Circle((x, y), 1.5, fill=False, ls='--', color='#999'))
          axt.text(x, y, p, ha='center', va='center', fontsize=14, color='#777', weight='bold')
      for q in done: axt.plot(q[:, 0], q[:, 1], '-', color='#9ecae1', lw=2)
      s = path[:min(k, len(path) - 1) + 1]
      axt.plot(s[:, 0], s[:, 1], '-', color='#1f77b4', lw=2); axt.plot(s[-1, 0], s[-1, 1], 'o', ms=12, color='#d62728', mec='k')
      axt.set_xlim(-OFF - U / 2, 7 * U - OFF + U / 2); axt.set_ylim(7 * U - OFF + U / 2, -OFF - U / 2)
      axt.set_aspect('equal'); axt.set_xticks([]); axt.set_yticks([]); axt.set_title('top view (real xy path)', fontsize=10)
      t1.set_text(f"walk {w['src']} -> {w['dst']}   step {min(k * 5, w['steps'])} / {w['steps']}" + ('   reached' if k == len(fr) - 1 and w['reached'] else ''))
      t2.set_text(label)
      fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
  done.append(path); frames += [frames[-1]] * 8
frames += [frames[-1]] * 10
out = pathlib.Path(a.out or run / f'replay_walk{a.walk}.mp4')
imageio.mimsave(out, frames, fps=10, macro_block_size=1)
print(out, wi, w['src'], w['dst'], w['steps'])
