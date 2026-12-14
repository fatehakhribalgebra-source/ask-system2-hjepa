# Where/what split from two frozen-ish parts (fateh, Dec 14): give the agent a place, it walks there on the SV (fast SVReg)
# latent alone (edge action u_ij, arrival = inside the latent kernel of the place, no colour check), then describe every
# frame by two parts: GEOMETRY (where) = PCA(2) of the fast SVReg latent, CONTENT (what) = PCA(2) of the raw frozen DINOv2 CLS token.
# A colour screen fills the whole frame (no where in it), so: geometry PCA is fit on the maze views only (walk + arrival);
# content PCA on maze views + the 4 screens (red, green, blue, white) shown once at each arrival.
# Defaults (stated): the 12 directed edges once each, starting at H; SV PCA fit on walk frames; DINO PCA fit on walk
# frames + screens. python -m experiments.keeper_cloud.place_split OUTDIR
import sys, json, time, pathlib, numpy as np
from system2.friston_games.pointmaze_walker import FourPlaceWalker, PLACES
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
w = FourPlaceWalker(arm_shift=0.3, kernel_q=0.8, colour_confirm=False, seed=42, cap=60, tol=0.5, log=[], checkpoints=False,
                    opt_steps=30, screens=True, fb_symbol='white', n_none=100, wm=None, level='fast_K1_D384_lam30')
FULL = []; orig = w._tick
def tick(ep, px=None):
    px = w.picture() if px is None else px; FULL.append(np.asarray(px)); return orig(ep, px)
w._tick = tick
seq = 'HACBHCABCHBAH'                                   # every directed edge between the 4 places once
idx = {p: i for i, p in enumerate(PLACES)}
w.place_at(0); legs, scr = [], []
SYMS = ('red', 'green', 'blue', 'white')
t0 = time.time()
for a, b in zip(seq, seq[1:]):
    n0 = len(FULL)
    got = w.walk(idx[a], idx[b])
    k, dk = w.nearest_place()
    legs.append(dict(edge=a + b, believed=PLACES[got], true=PLACES[k] if dk < w.tol else None, ticks=len(FULL) - n0,
                     sec=w.log[-1]['seconds']))
    print(legs[-1], flush=True)
    for s in SYMS:                                      # the screens the game would show here
        px = w.screen.frame(s, w.picture()); scr.append((s, PLACES[k] if dk < w.tol else '?', px, w._state()))
walk_sec = time.time() - t0
T = w.T; xy = np.array(T['xy']); Zsv = np.array(T['z'])
st = [dict(qpos=q, qvel=v) for q, v in zip(T['qpos'], T['qvel'])]
w.read = 'dino_cls'
Dw = np.stack([w.read_feat(p, s) for p, s in zip(FULL, st)])
Ds = np.stack([w.read_feat(p, s) for _, _, p, s in scr]); Ss = np.stack([w.latent(p, s) for _, _, p, s in scr])
def pca(X, k=2):
    m = X.mean(0); U, S, Vt = np.linalg.svd(X - m, full_matrices=False); return m, Vt[:k], (S ** 2 / (S ** 2).sum())[:k]
msv, Vsv, vsv = pca(Zsv); mdn, Vdn, vdn = pca(np.r_[Dw, Ds])
P = lambda X, m, V: (X - m) @ V.T
sv_w, dn_w, sv_s, dn_s = P(Zsv, msv, Vsv), P(Dw, mdn, Vdn), P(Ss, msv, Vsv), P(Ds, mdn, Vdn)
def r2(F, Y):                                           # linear readout of true x, y (in-sample, 2 features)
    A = np.c_[F, np.ones(len(F))]; B = np.linalg.lstsq(A, Y, rcond=None)[0]; e = Y - A @ B
    return float(1 - (e ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
lab = np.array([s for s, *_ in scr])
def loo_nc(F, y):                                       # leave-one-out nearest class centre
    ok = 0
    for i in range(len(F)):
        m = np.ones(len(F), bool); m[i] = False
        c = {k: F[m & (y == k)].mean(0) for k in set(y)}; ok += min(c, key=lambda k: np.linalg.norm(F[i] - c[k])) == y[i]
    return ok / len(F)
plain_idx = np.linspace(0, len(Dw) - 1, len(scr)).astype(int)   # plain maze views as a 5th class
Fw = np.r_[dn_s, dn_w[plain_idx]]; Fs = np.r_[sv_s, sv_w[plain_idx]]; y5 = np.r_[lab, ['plain'] * len(plain_idx)]
res = dict(legs=legs, reached=f"{sum(l['believed'] == l['edge'][1] for l in legs)}/{len(legs)}",
           true_at_target=f"{sum(l['true'] == l['edge'][1] for l in legs)}/{len(legs)}", walk_min=round(walk_sec / 60, 1),
           frames=len(FULL), sv_var=[round(float(v), 3) for v in vsv], dino_var=[round(float(v), 3) for v in vdn],
           position_r2=dict(geometry=round(r2(sv_w, xy), 3), content=round(r2(dn_w, xy), 3)),
           colour_read_5class=dict(content=round(loo_nc(Fw, y5), 3), geometry=round(loo_nc(Fs, y5), 3)),
           colour_read_4screens=dict(content=round(loo_nc(dn_s, lab), 3), geometry=round(loo_nc(sv_s, lab), 3)))
print(json.dumps({k: v for k, v in res.items() if k != 'legs'}, indent=1))
json.dump(res, open(out / 'place_split.json', 'w'), indent=1)
np.savez_compressed(out / 'place_split.npz', xy=xy, sv_w=sv_w, dn_w=dn_w, sv_s=sv_s, dn_s=dn_s, lab=lab,
                    at=np.array([a for _, a, _, _ in scr]), ep=np.array(T['ep']))
# figure: left WHERE (SV PCA, walk coloured by true position, screens as squares), right WHAT (DINO PCA)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SC = dict(red='#e0302a', green='#2fae3c', blue='#2f6fe0', white='#ffffff'); PCOL = dict(H='#7b4fd6', A='#e0a100', C='#0aa5a5', B='#d63384')
nx = (xy - xy.min(0)) / (np.ptp(xy, 0) + 1e-9)
cw = np.c_[0.15 + 0.7 * nx[:, 0], 0.35 + 0.3 * (1 - nx[:, 1]), 0.15 + 0.7 * nx[:, 1]]
fig, ax = plt.subplots(1, 2, figsize=(13, 6), dpi=120)
for a_, (Fw_, Fs_, ttl, v) in zip(ax, ((sv_w, sv_s, 'Geometry (where): PCA of the fast SVReg latent', vsv), (dn_w, dn_s, 'Content (what): PCA of raw DINOv2 CLS', vdn))):
    a_.scatter(Fw_[:, 0], Fw_[:, 1], c=cw, s=6, alpha=.7, label='walk frames (colour = true position)')
    for s in SYMS:
        m = lab == s; a_.scatter(Fs_[m, 0], Fs_[m, 1], marker='s', s=70, c=SC[s], edgecolors='k', linewidths=.8, label=f'{s} screen')
    if Fw_ is sv_w:
        for p in PLACES:
            ends = [np.flatnonzero(np.array(T['ep']) == e).max() for e in range(len(w.legs)) if w.legs[e]['to'] == p]
            q = Fw_[ends].mean(0); a_.scatter(*q, s=220, c=PCOL[p], edgecolors='w', linewidths=2, zorder=5); a_.annotate(p, q, xytext=(8, 8), textcoords='offset points', fontsize=14, weight='bold', color=PCOL[p])
    a_.set_title(f'{ttl}  (PC1 {v[0]*100:.0f}%, PC2 {v[1]*100:.0f}%)'); a_.set_xlabel('PC1'); a_.set_ylabel('PC2'); a_.grid(alpha=.2)
ax[1].legend(loc='best', fontsize=8, framealpha=.9)
fig.suptitle(f"Agent sent to H→A→C→B→H→C→A→B→C→H→B→A→H: reached {res['reached']} (true place {res['true_at_target']}).  "
             f"Position R² from geometry {res['position_r2']['geometry']} vs content {res['position_r2']['content']};  "
             f"colour read from content {res['colour_read_5class']['content']*100:.0f}% vs geometry {res['colour_read_5class']['geometry']*100:.0f}%", fontsize=10)
fig.tight_layout(); fig.savefig(out / 'place_split.png'); print('saved', out / 'place_split.png')
