# Data for the 3D 'game playing' page: same PCA as latent_3d.py, plus the 4 encoded screens and a timeline of every
# tick and screen the encoder saw, labelled with trial / move / result. Saved latents only (screens from encode_screens.py).
import json, sys, numpy as np
from experiments.keeper_cloud import latent_graph_viz as V
from system2.friston_games.keeper import BALL_SYMBOLS
res, out = sys.argv[1], sys.argv[2]
d, m, g, T, W, L = V.load(res); S = np.load(f'{res}/screens_fast.npz')
P = ['H', 'C', 'A', 'B']
Zp = np.stack([m[f'{p}_zplace'] for p in P]); Zk = np.concatenate([m[f'{p}_z'] for p in P])
# screens enter the PCA as often as the encoder saw them in the game (counted from the trials), so axis 3 can show them
from collections import Counter
seen = Counter()
for tr in T:
    for st in tr['steps']:
        v = BALL_SYMBOLS[st.get('vis_true', st['vis'])]
        if v != 'none': seen[v] += 1
        if st['choice'] and st.get('fb_true', st['fb']) == 1: seen['white'] += 1
Zs = np.concatenate([np.repeat(S[k][None], seen[k], 0) for k in S.files])
X = np.concatenate([d['z'], Zk, Zp, Zs]).astype(np.float64); mu = X.mean(0)
_, s, Vt = np.linalg.svd(X - mu, full_matrices=False); V3 = Vt[:3]; var = s**2 / (s**2).sum()
labels = [f'PC{i + 1} {var[i]:.0%}' for i in range(3)]
if '--split' in sys.argv:
    # fateh, Dec 13: places get the first two axes (PCA of walk frames + places only), colours get the third (first PC of
    # the 4 screen latents), with its part inside the place plane removed so the third axis shows only what is new
    Xm = np.concatenate([d['z'], Zk, Zp]).astype(np.float64); mu = Xm.mean(0)
    _, s, Vt = np.linalg.svd(Xm - mu, full_matrices=False); var = s**2 / (s**2).sum()
    Zs4 = np.stack([S[k] for k in S.files]).astype(np.float64)
    _, ss, Vs = np.linalg.svd(Zs4 - Zs4.mean(0), full_matrices=False)
    a = Vs[0] - Vt[:2].T @ (Vt[:2] @ Vs[0]); overlap = float(1 - np.linalg.norm(a)**2); a /= np.linalg.norm(a)
    if ((Zs4 - mu) @ a).mean() < 0: a = -a
    V3 = np.stack([Vt[0], Vt[1], a])
    svar = ss**2 / (ss**2).sum()
    var = np.array([var[0], var[1], svar[0]])
    labels = [f'place PC1 {var[0]:.0%}', f'place PC2 {var[1]:.0%}', f'colour axis {svar[0]:.0%}']
    print('split: screen PC1 share inside place plane', round(overlap, 3), 'cos with place PC1', round(float(Vs[0] @ Vt[0]), 3))
pr = lambda z: ((np.asarray(z, np.float64) - mu) @ V3.T).round(3).tolist()
scr = {k: pr(S[k]) for k in S.files}
cap = {k: round(float(np.linalg.norm(V3 @ (S[k] - mu))**2 / np.linalg.norm(S[k] - mu)**2), 3) for k in S.files}
dist = {k: {p: round(float(np.linalg.norm(Zp[i] - S[k])), 1) for i, p in enumerate(P)} for k in S.files}
dec, ct = V.decisions(T, W, L)
CN = {'centre': 'C', 'left': 'A', 'right': 'B', 'start': 'H'}
tl, played, right, wrong = [], -1, 0, 0
for o in dec:
    t, sidx = o['trial'], o['step']; st = T[t - 1]['steps'][sidx - 1]
    first = o['ticks'][0] if o['ticks'] else played + 1
    for k in range(played + 1, first):                 # return walk to H between trials
        tl.append(dict(k=k, t=t, s=0, txt=f'back to H for trial {t}')); played = k
    for k in o['ticks']:
        tl.append(dict(k=int(k), t=t, s=sidx, txt=f'move {sidx}: walking {o["src"]} to {o["dst"]}')); played = max(played, int(k))
    place = o['dst']; vis = BALL_SYMBOLS[st.get('vis_true', st['vis'])]
    if vis != 'none':
        tl += [dict(scr=vis, at=place, t=t, s=sidx, txt=f'move {sidx}: at {place}, the encoder sees a {vis} screen')] * 14
    else:
        tl += [dict(k=played, t=t, s=sidx, txt=f'move {sidx}: at {place}, plain maze view')] * 6
    if st['choice']:
        ok = st.get('fb_true', st['fb']) == 1; right += ok; wrong += not ok
        c = BALL_SYMBOLS[st['choice']]
        e = dict(t=t, s=sidx, r=right, w=wrong, txt=f'move {sidx}: touched {c} at {place}: ' + ('correct, white screen' if ok else 'wrong, no screen'))
        tl += [dict(e, scr='white', at=place) if ok else dict(e, k=played)] * 14
for e in tl:
    e.setdefault('r', right if False else None)
# carry the running tally forward
r = w = 0
for e in tl:
    if e.get('r') is not None: r, w = e['r'], e['w']
    e['r'], e['w'] = r, w
xy = d['xy']; lo, hi = xy.min(0), xy.max(0)
J = dict(var=np.asarray(var[:3]).round(4).tolist(), labels=labels, pts=pr(d['z']), nxy=((xy - lo) / (hi - lo)).round(3).tolist(),
         places={p: pr(Zp[i]) for i, p in enumerate(P)}, edges=[[a, b] for a in P for b in P if a < b],
         screens=scr, screen_seen=dict(seen), screen_cap=cap, screen_dist=dist, commit=ct, tl=tl, n_trials=len(T))
json.dump(J, open(f'{out}/latent3d_play.json', 'w'), separators=(',', ':'))
print(len(tl), 'timeline frames; commit', ct, 'final tally', r, w, 'cap', cap)
