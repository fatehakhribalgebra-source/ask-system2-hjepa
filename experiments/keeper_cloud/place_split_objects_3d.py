"""3D page for the object split: floor = geometry PCA(2) (fast SVReg head), height = DINOv2 CLS PC1/2/3 measured
from the mean plain maze view. Each object view stands on the floor point the head gave that frame.
usage: python -m experiments.keeper_cloud.place_split_objects_3d RES_DIR OUT_HTML"""
import base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from system2.friston_games.scene_objects import OBJECTS

WALK_REP, OBJ_REP = 3, 15


def jpg(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, 'JPEG', quality=80); return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def main(res, out):
    res = Path(res); d = np.load(res / 'place_split_objects.npz'); fr = np.load(res / ('frames224.npz' if (res / 'frames224.npz').exists() else 'frames112.npz'))
    js = json.loads((res / 'place_split_objects.json').read_text())
    xy, sv, dn, ep = d['xy'], d['sv_w'], d['dn_w'], d['ep']
    sv_o, dn_o, lab, at, ok = d['sv_o'], d['dn_o'], d['lab'], d['at'], d['ok']
    legs = js['legs']
    nxy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    arr = {}
    for i, lg in enumerate(legs):
        arr.setdefault(lg['true'], []).append(sv[int(np.where(ep == i)[0][-1])])
    arr.setdefault(legs[0]['edge'][0], []).append(sv[0])
    places = {p: np.mean(v, 0).round(3).tolist() for p, v in arr.items()}
    names = list(places); edges = [[a, b] for i, a in enumerate(names) for b in names[i + 1:]]
    ext = float(np.ptp(np.r_[sv, sv_o], 0).max())
    tl, reached, j = [], 0, 0
    for i, lg in enumerate(legs):
        a, b = lg['edge'][0], lg['edge'][1]; ks = np.where(ep == i)[0]
        for k in ks:
            tl += [dict(k=int(k), t=i + 1, txt=f'walk {i+1}: walking {a} to {b}', tally=f'{reached} of 12 places reached')] * WALK_REP
        reached += lg['true'] == b
        for _ in OBJECTS:
            assert at[j] == b
            tl += [dict(k=int(ks[-1]), j=j, t=i + 1, at=b, txt=f'at {b}: the world puts {"an" if lab[j][0] in "aeiou" else "a"} {lab[j]} here',
                        tally=f'{reached} of 12 places reached')] * OBJ_REP
            j += 1
    maze = dn.mean(0)
    pos_err = js['object_views_position_err']
    common = [['Where the head puts object views', f"{pos_err['median']:.2f} cells", f"median error from the true spot (max {pos_err['max']:.2f}); plain views R² {js['position_r2']['geometry']:.2f}"],
              ['Object read', f"{round(js['object_read_5class']['content']*100)}% vs {round(js['object_read_5class']['geometry']*100)}%",
               'DINOv2 vs geometry, nearest centre over 4 objects and plain maze']]
    D = {}
    for key, ax in (('pc1', 0), ('pc2', 1), ('pc3', 2)):
        h = dn_o[:, ax] - maze[ax]; K = round(0.6 * ext / float(np.abs(h).max()), 3)
        means = {o: float(h[lab == o].mean()) for o in OBJECTS}
        D[key] = dict(pts=sv.round(3).tolist(), nxy=nxy.round(3).tolist(), pz=(dn[:, ax] - maze[ax]).round(3).tolist(),
                      floor_var=js['sv_var'], places=places, edges=edges, K=K,
                      zmax=round(float(np.abs(h).max()) * K, 3), zlab=f"DINOv2 PC{ax+1} {round(js['dino_var'][ax]*100)}%",
                      obj=[dict(x=round(float(sv_o[n, 0]), 3), y=round(float(sv_o[n, 1]), 3), h=round(float(h[n]), 3), o=str(lab[n]), at=str(at[n])) for n in range(len(lab))],
                      tl=tl, n_trials=len(legs),
                      facts=[['Floor', f"geometry {round(sum(js['sv_var'])*100)}%", "of the plain walk on the head's first 2 axes"],
                             ['Height', f"DINOv2 PC{ax+1} {round(js['dino_var'][ax]*100)}%", f'raw CLS, from the mean plain view; drawn ×{K}'],
                             ['Object heights', ' · '.join(f'{o} {v:+.1f}' for o, v in sorted(means.items(), key=lambda x: -x[1])),
                              f'plain maze views {dn[:, ax].std():.1f} spread around 0']] + common,
                      note=(f"The agent walked all 12 edges between H, A, B and C and was at the true place {js['true_at_target']}. "
                            "On each arrival the world put an apple, a cheese, a blue triangle and a purple star at the place, one at a time, with the agent on top. "
                            "Every view stands on the floor where the fast level's geometry head puts that frame, and at the height frozen DINOv2 gives it."))
    IMG = dict(walk=[jpg(a) for a in fr['walk']], obj=[jpg(a) for a in fr['obj']])
    tpl = (Path(__file__).parent / 'objects3d_template.html').read_text()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(tpl.replace('<<DATA>>', json.dumps(D, separators=(',', ':'))).replace('<<IMG>>', json.dumps(IMG)))
    print(out, len(tl), {k: v['K'] for k, v in D.items()})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
