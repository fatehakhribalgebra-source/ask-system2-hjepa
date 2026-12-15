"""3D page for a scene-ball PointMaze three-ball game (Dec 15): floor = PCA(2) of the geometry latent (fast level) of
every walk tick, height = DINOv2 CLS PC1/2/3 from the mean plain view. Each ball view (the colour seen on arrival, and
the white ball after a correct touch) is re-rendered exactly as the game drew it and stands on the floor point the head
gives that frame. usage: python -m experiments.keeper_cloud.game_scene_3d RES OUT_HTML"""
import base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from system2.friston_games.keeper import BALL_SYMBOLS
from system2.friston_games.pointmaze_walker import FourPlaceWalker
from system2.friston_games.three_ball import WHERE_TO_PLACE, decode

PL = ('H', 'C', 'A', 'B'); CN = ('red', 'green', 'blue'); WALK_REP, BALL_REP = 1, 10


def jpg(a, q=80):
    b = io.BytesIO(); Image.fromarray(np.asarray(a, np.uint8)).save(b, 'JPEG', quality=q); return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def main(res, out, mode='scene'):
    r = Path(res)
    trials = json.loads((r / 'trials.json').read_text())['trials']
    walks = json.loads((r / 'walks.json').read_text()); legs = json.loads((r / 'legs.json').read_text())
    T = np.load(r / 'keeper_ticks.npz'); xy, Zg = T['xy'], T['z']
    w = FourPlaceWalker(arm_shift=0.3, kernel_q=0.8, colour_confirm=True, seed=42, cap=60, tol=0.5, log=[], checkpoints=False,
                        opt_steps=30, screens=True, fb_symbol='white', n_none=0, wm=None, level='fast_K1_D384_lam30',
                        read='dino_cls', screen_mode=mode)
    from system2.friston_games.scene_objects import SHAPE_OF
    nm = (lambda c: f'{c} {SHAPE_OF[c]}') if mode == 'shapes' else (lambda c: f'{c} ball')
    st = lambda p: dict(qpos=np.asarray(p, float), qvel=np.zeros(2))
    li, wl = 0, []
    for x in walks:
        wl.append(legs[li:li + len(x['legs'])]); li += len(x['legs'])
    tl, views, ticks_used, wi = [], [], set(), 0
    here, kt = xy[0], 0
    commit = 99
    for tr in trials:
        t, own = tr['trial'], set(tr['walks']); right = wrong = 0
        def walk(k, txt):
            for lg in wl[k]:
                for tk in lg['ticks']:
                    tl.append(dict(k=int(tk), t=t, txt=txt, tally=f'{right} right · {wrong} wrong')); ticks_used.add(int(tk))
        while wi < len(walks) and wi not in own:
            walk(wi, f"walking {walks[wi]['src']} to {walks[wi]['dst']} (back to start)"); wi += 1
        place = 'H'
        for s in tr['steps']:
            w2, touch = decode(s['u'], True); dst = PL[WHERE_TO_PLACE[w2]]
            if dst != place and wi < len(walks):
                k = wi; wi += 1
                walk(k, f"walking {walks[k]['src']} to {walks[k]['dst']}" + (', to touch the ball' if touch else ', to look'))
                here = xy[wl[k][-1]['ticks'][-1]]; kt = int(wl[k][-1]['ticks'][-1])
            place = PL[s['arrived']]
            vis = BALL_SYMBOLS[s.get('vis_true', s['vis'])]
            if vis != 'none':
                views.append((vis, place, w.screen.frame(vis, None, here), here, kt))
                tl += [dict(k=kt, j=len(views) - 1, t=t, at=place, txt=f"at {place}: sees a {nm(vis)} (read {BALL_SYMBOLS[s['vis']]})",
                            tally=f'{right} right · {wrong} wrong')] * BALL_REP
            if s['choice']:
                ok = s.get('fb_true', s['fb']) == 1; right += ok; wrong += not ok
                if ok:
                    views.append(('white', place, w.screen.frame('white', None, here), here, kt))
                    tl += [dict(k=kt, j=len(views) - 1, t=t, at=place, txt=f'touched the {CN[s["choice"] - 1]} ball: correct, the {nm("white")} appears',
                                tally=f'{right} right · {wrong} wrong')] * BALL_REP
                else:
                    tl += [dict(k=kt, t=t, txt=f'touched the {CN[s["choice"] - 1]} ball: wrong, nothing appears', tally=f'{right} right · {wrong} wrong')] * BALL_REP
        if commit == 99 and tr.get('log_odds') is not None and tr['log_odds'] >= 16:
            commit = t
    # features
    w.read = 'dino_cls'
    walk_px = [w.S.image(p) for p in xy]
    Dw = np.stack([w.read_feat(p, st(q)) for p, q in zip(walk_px, xy)])
    Dv = np.stack([w.read_feat(v[2], st(v[3])) for v in views]); Gv = np.stack([w.latent(v[2], st(v[3])) for v in views])
    mg = Zg.mean(0); _, Sg, Vg = np.linalg.svd(Zg - mg, full_matrices=False); Vg = Vg[:2]; vg = (Sg ** 2 / (Sg ** 2).sum())[:2]
    X = np.r_[Dw, Dv]; md = X.mean(0); _, Sd, Vd = np.linalg.svd(X - md, full_matrices=False); Vd = Vd[:3]; vd = (Sd ** 2 / (Sd ** 2).sum())[:3]
    gw, gv = (Zg - mg) @ Vg.T, (Gv - mg) @ Vg.T; dw, dv = (Dw - md) @ Vd.T, (Dv - md) @ Vd.T
    # places = mean geometry of the last tick of the walks that ended there
    arr = {}
    for k, x in enumerate(walks):
        arr.setdefault(x['dst'], []).append(gw[wl[k][-1]['ticks'][-1]])
    arr.setdefault('H', []).append(gw[0])
    places = {p: np.mean(v, 0).round(3).tolist() for p, v in arr.items()}
    names = list(places); edges = [[a, b] for i, a in enumerate(names) for b in names[i + 1:]]
    nxy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    ext = float(np.ptp(np.r_[gw, gv], 0).max()); lab = np.array([v[0] for v in views])
    plain = dw.mean(0)
    gerr = np.array([np.linalg.norm(gv[j] - gw[views[j][4]]) for j in range(len(views))])
    D = {}
    for key, ax in (('pc1', 0), ('pc2', 1), ('pc3', 2)):
        h = dv[:, ax] - plain[ax]; K = round(0.6 * ext / float(np.abs(h).max()), 3)
        means = {o: float(h[lab == o].mean()) for o in ('red', 'green', 'blue', 'white') if (lab == o).any()}
        D[key] = dict(pts=gw.round(3).tolist(), nxy=nxy.round(3).tolist(), pz=(dw[:, ax] - plain[ax]).round(3).tolist(),
                      floor_var=[round(float(v), 3) for v in vg], places=places, edges=edges, K=K, commit=commit,
                      zmax=round(float(np.abs(h).max()) * K, 3), zlab=f'DINOv2 PC{ax+1} {round(float(vd[ax])*100)}%',
                      obj=[dict(x=round(float(gv[n, 0]), 3), y=round(float(gv[n, 1]), 3), h=round(float(h[n]), 3), o=str(lab[n]), at=views[n][1]) for n in range(len(views))],
                      tl=tl, n_trials=len(trials),
                      facts=[['Floor', f'geometry {round(float(vg.sum())*100)}%', "of the walk on the head's first 2 axes"],
                             ['Height', f'DINOv2 PC{ax+1} {round(float(vd[ax])*100)}%', f'raw CLS, from the mean plain view; drawn ×{K}'],
                             ['Outcome heights', ' · '.join(f'{o} {v:+.1f}' for o, v in sorted(means.items(), key=lambda x: -x[1])),
                              f'plain maze views {dw[:, ax].std():.1f} spread around 0'],
                             ['Outcome views', f'{len(views)}', f'geometry moves {np.median(gerr):.1f} from the plain view at the same spot (walk spread {np.linalg.norm(gw - gw.mean(0), axis=1).mean():.1f})']],
                      note=(f'{len(trials)} trials. Each ' + ('outcome appears as its own shape (red triangle, green square, blue circle, white star = correct)' if mode == 'shapes' else 'ball appears') + ' in the maze at the place the agent reached, about one cell wide, with the agent on top; '
                            'System 2 reads its colour from frozen DINOv2 and walks by the fast level\'s geometry latent. '
                            'Every view stands on the floor where the geometry head puts that frame, at the height DINOv2 gives it.'))
    sm = lambda a: np.asarray(Image.fromarray(np.asarray(a, np.uint8)).resize((160, 160), Image.LANCZOS))
    IMG = dict(walk=[jpg(sm(p), 70) if i in ticks_used else '' for i, p in enumerate(walk_px)], obj=[jpg(v[2]) for v in views])
    tpl = (Path(__file__).parent / 'game3d_template.html').read_text()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(tpl.replace('<<DATA>>', json.dumps(D, separators=(',', ':'))).replace('<<IMG>>', json.dumps(IMG)).replace('<<SHAPES>>', json.dumps(SHAPE_OF if mode == 'shapes' else {})))
    print(out, len(tl), len(views), commit, {k: v['K'] for k, v in D.items()})


if __name__ == '__main__':
    main(*sys.argv[1:4])
