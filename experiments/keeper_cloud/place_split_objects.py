# Where/what split with objects in the scene (fateh, Dec 14 late: "not the colours, the food and shapes ... put what DINO
# saw on where the head thinks it is; 1st 2 from SV, 3rd from DINO"). As place_split.py, but on each arrival the world
# puts one object at a time at the place (apple, cheese, blue triangle, purple star, about one cell wide), drawn into the
# view with the ball on top, so the maze stays visible. Every frame, plain or with an object, gets GEOMETRY = the fast
# SVReg latent (where the head thinks it is) and CONTENT = raw frozen DINOv2 CLS (what DINO saw).
# Geometry PCA(2) is fit on the plain walk frames; object frames are projected into it. Content PCA on all frames.
# python -m experiments.keeper_cloud.place_split_objects OUTDIR
import sys, json, time, pathlib, numpy as np
from system2.friston_games.pointmaze_walker import FourPlaceWalker, PLACES
from system2.friston_games.scene_objects import OBJECTS, fit_pixel_map, draw
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
w = FourPlaceWalker(arm_shift=0.3, kernel_q=0.8, colour_confirm=False, seed=42, cap=60, tol=0.5, log=[], checkpoints=False,
                    opt_steps=30, screens=True, fb_symbol='white', n_none=100, wm=None, level='fast_K1_D384_lam30')
free = np.argwhere(~np.asarray(w.walls)) + w.MID
A = fit_pixel_map(w.S.image, free); cell = float(np.linalg.norm(A[0]))
def with_object(obj, place):
    xy = w.cur_xy(); on, off = w.S.image(xy, True), w.S.image(xy, False)
    ball = np.abs(on.astype(int) - off.astype(int)).sum(-1) > 30
    im = draw(off, obj, np.r_[w.xy[place], 1] @ A, cell); im[ball] = on[ball]     # the agent stays on top of the object
    return im
FULL = []; orig = w._tick
def tick(ep, px=None):
    px = w.picture() if px is None else px; FULL.append(np.asarray(px)); return orig(ep, px)
w._tick = tick
seq = 'HACBHCABCHBAH'
idx = {p: i for i, p in enumerate(PLACES)}
w.place_at(0); legs, obs = [], []
t0 = time.time()
for a, b in zip(seq, seq[1:]):
    n0 = len(FULL); got = w.walk(idx[a], idx[b]); k, dk = w.nearest_place()
    legs.append(dict(edge=a + b, believed=PLACES[got], true=PLACES[k] if dk < w.tol else None, ticks=len(FULL) - n0, sec=w.log[-1]['seconds']))
    print(legs[-1], flush=True)
    for o in OBJECTS:
        obs.append((o, PLACES[k], with_object(o, k), w._state(), w.cur_xy(), len(FULL) - 1))
walk_sec = time.time() - t0
T = w.T; xy = np.array(T['xy']); Zsv = np.array(T['z']); ep = np.array(T['ep'])
st = [dict(qpos=q, qvel=v) for q, v in zip(T['qpos'], T['qvel'])]
w.read = 'dino_cls'
Dw = np.stack([w.read_feat(p, s) for p, s in zip(FULL, st)])
Do = np.stack([w.read_feat(o[2], o[3]) for o in obs]); So = np.stack([w.latent(o[2], o[3]) for o in obs])
def pca(X, k=3):
    m = X.mean(0); U, S, Vt = np.linalg.svd(X - m, full_matrices=False); return m, Vt[:k], (S ** 2 / (S ** 2).sum())[:k]
msv, Vsv, vsv = pca(Zsv, 2); mdn, Vdn, vdn = pca(np.r_[Dw, Do], 3)
P = lambda X, m, V: (X - m) @ V.T
sv_w, sv_o, dn_w, dn_o = P(Zsv, msv, Vsv), P(So, msv, Vsv), P(Dw, mdn, Vdn), P(Do, mdn, Vdn)
lab = np.array([o[0] for o in obs]); at = np.array([o[1] for o in obs]); oxy = np.array([o[4] for o in obs]); ok_ = np.array([o[5] for o in obs])
def r2(F, Y):
    Aa = np.c_[F, np.ones(len(F))]; B = np.linalg.lstsq(Aa, Y, rcond=None)[0]; e = Y - Aa @ B
    return float(1 - (e ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()), B
def loo_nc(F, y):
    ok = 0
    for i in range(len(F)):
        m = np.ones(len(F), bool); m[i] = False
        c = {k: F[m & (y == k)].mean(0) for k in set(y)}; ok += min(c, key=lambda k: np.linalg.norm(F[i] - c[k])) == y[i]
    return ok / len(F)
r2g, Bg = r2(sv_w, xy)
pred_o = np.c_[sv_o, np.ones(len(sv_o))] @ Bg                        # where the head puts an object frame, in maze units
shift = np.linalg.norm(sv_o - sv_w[ok_], axis=1)                     # geometry move from the plain view at the same spot
spread = float(np.linalg.norm(sv_w - sv_w.mean(0), axis=1).mean())
plain_idx = np.linspace(0, len(Dw) - 1, len(obs)).astype(int)
y5 = np.r_[lab, ['plain'] * len(plain_idx)]
res = dict(legs=legs, reached=f"{sum(l['believed'] == l['edge'][1] for l in legs)}/{len(legs)}",
           true_at_target=f"{sum(l['true'] == l['edge'][1] for l in legs)}/{len(legs)}", walk_min=round(walk_sec / 60, 1),
           frames=len(FULL), object_views=len(obs), sv_var=[round(float(v), 3) for v in vsv], dino_var=[round(float(v), 3) for v in vdn],
           position_r2=dict(geometry=round(r2g, 3), content=round(r2(dn_w[:, :2], xy)[0], 3)),
           object_views_position_err=dict(median=round(float(np.median(np.abs(pred_o - oxy).max(1))), 3), max=round(float(np.abs(pred_o - oxy).max()), 3), unit='maze cells (max norm)'),
           object_geometry_shift=dict(median=round(float(np.median(shift)), 2), max=round(float(shift.max()), 2), walk_spread=round(spread, 2)),
           object_read_5class=dict(content=round(loo_nc(np.r_[dn_o, dn_w[plain_idx]], y5), 3), geometry=round(loo_nc(np.r_[sv_o, sv_w[plain_idx]], y5), 3)),
           object_read_4=dict(content=round(loo_nc(dn_o, lab), 3), geometry=round(loo_nc(sv_o, lab), 3)),
           place_of_object_views=dict(geometry=round(loo_nc(sv_o, at), 3), content=round(loo_nc(dn_o, at), 3)))
print(json.dumps({k: v for k, v in res.items() if k != 'legs'}, indent=1))
json.dump(res, open(out / 'place_split_objects.json', 'w'), indent=1)
np.savez_compressed(out / 'place_split_objects.npz', xy=xy, ep=ep, sv_w=sv_w, dn_w=dn_w, sv_o=sv_o, dn_o=dn_o, lab=lab, at=at, oxy=oxy, ok=ok_)
from PIL import Image
small = lambda im: np.asarray(Image.fromarray(np.asarray(im, np.uint8)).resize((112, 112), Image.LANCZOS))
np.savez_compressed(out / 'frames112.npz', walk=np.stack([small(f) for f in FULL]), obj=np.stack([small(o[2]) for o in obs]))
pick = [i for i in range(len(obs)) if i // 4 in (0, 1)]               # first two arrivals, all 4 objects
Image.fromarray(np.concatenate([obs[i][2] for i in pick], 1)).save(out / 'object_views.png')
