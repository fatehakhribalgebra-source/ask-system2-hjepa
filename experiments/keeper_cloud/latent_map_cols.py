# fateh, Dec 13 09:30: everything that is not a colour screen lies flat on the floor at its place-PCA PC1, PC2 (PCA of walk
# frames + places only). Each colour screen stands above the place where it was shown (A, B, C), at that place's PC1, PC2,
# and its height is its value on PC1 of a separate PCA of the colour screens. Two PCAs, no mixing. Saved latents only.
import json, sys, numpy as np
res, out = sys.argv[1], sys.argv[2]
J = json.load(open(f'{out}/latent3d_play.json'))          # timeline, colours by position etc. (latent_3d_play.py)
d = np.load(f'{res}/keeper_ticks.npz'); m = np.load(f'{res}/map.npz'); S = np.load(f'{res}/screens_fast.npz')
P = ['H', 'C', 'A', 'B']
Zp = np.stack([m[f'{p}_zplace'] for p in P]); Zk = np.concatenate([m[f'{p}_z'] for p in P])
X = np.concatenate([d['z'], Zk, Zp]).astype(np.float64); mu = X.mean(0)
_, s, Vt = np.linalg.svd(X - mu, full_matrices=False); var = s**2 / (s**2).sum()
fl = lambda z: ((np.asarray(z, np.float64) - mu) @ Vt[:2].T).round(3).tolist()
names = list(S.files); Zs = np.stack([S[k] for k in names]).astype(np.float64)
ms = Zs.mean(0); _, ss, Vs = np.linalg.svd(Zs - ms, full_matrices=False); svar = ss**2 / (ss**2).sum()
h = (Zs - ms) @ Vs[0]
if h[names.index('white')] < 0: h = -h
height = {k: round(float(v), 3) for k, v in zip(names, h)}
# which colour was shown at which place in this game
shown = sorted({(e['at'], e['scr']) for e in J['tl'] if e.get('scr')})
out_j = dict(floor_var=var[:2].round(4).tolist(), colour_var=svar.round(4).tolist(), pts=fl(d['z']), nxy=J['nxy'],
             places={p: fl(Zp[i]) for i, p in enumerate(P)}, edges=J['edges'], height=height,
             shown=[list(x) for x in shown], tl=J['tl'], commit=J['commit'], n_trials=J['n_trials'],
             screen_gap={a: {b: round(float(np.linalg.norm(S[a] - S[b])), 1) for b in names} for a in names})
for e in out_j['tl']:
    e.pop('cap', None)
json.dump(out_j, open(f'{out}/latent_map_cols.json', 'w'), separators=(',', ':'))
print(json.dumps(dict(floor=out_j['floor_var'], colour=out_j['colour_var'], height=height, shown=shown)))
