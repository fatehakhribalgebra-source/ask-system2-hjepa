"""Build the 3D page for the place split test.

Floor = geometry PCA(2) of the walk frames (fast SVReg head).
Height = one principal axis of raw DINOv2 CLS content (PC1 or PC2), measured from the
mean maze view, so maze views lie flat and the colour screens stand apart.
A screen fills the whole frame, so its dots are drawn above the place where it was shown.

usage: python -m experiments.keeper_cloud.place_split_3d RES_DIR OUT_HTML
"""
import json, sys
from pathlib import Path
import numpy as np

COLS = ['red', 'green', 'blue', 'white']
WALK_REP, SCREEN_REP = 3, 15


def main(res, out):
    res = Path(res)
    d = np.load(res / 'place_split.npz')
    js = json.loads((res / 'place_split.json').read_text())
    xy, sv, dn, ep = d['xy'], d['sv_w'], d['dn_w'], d['ep']
    dn_s, lab, at = d['dn_s'], d['lab'], d['at']
    legs = js['legs']
    nxy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    # places: mean geometry of the arrival frame of each leg, by destination; H also from the first frame
    arr = {}
    for i, lg in enumerate(legs):
        k = int(np.where(ep == i)[0][-1])
        arr.setdefault(lg['true'], []).append(sv[k])
    arr.setdefault(legs[0]['edge'][0], []).append(sv[0])
    places = {p: np.mean(v, 0).round(3).tolist() for p, v in arr.items()}
    names = list(places)
    edges = [[a, b] for i, a in enumerate(names) for b in names[i + 1:]]
    ext = float(np.ptp(sv, 0).max())

    # timeline
    tl, reached = [], 0
    s_idx = 0
    for i, lg in enumerate(legs):
        a, b = lg['edge'][0], lg['edge'][1]
        ks = np.where(ep == i)[0]
        for k in ks:
            tl += [dict(k=int(k), t=i + 1, txt=f'walk {i+1}: walking {a} to {b}',
                        tally=f'{reached} of 12 places reached')] * WALK_REP
        reached += lg['true'] == b
        for c in COLS:
            assert at[s_idx] == b and lab[s_idx] == c, (s_idx, at[s_idx], lab[s_idx])
            s_idx += 1
            tl += [dict(k=int(ks[-1]), t=i + 1, txt=f'at {b}: {c} screen, read in content',
                        scr=c, at=b, tally=f'{reached} of 12 places reached')] * SCREEN_REP

    maze = dn.mean(0)
    facts_common = [
        ['Position from the latent', f"R² {js['position_r2']['geometry']:.2f} vs {js['position_r2']['content']:.2f}",
         'linear fit of true x, y from geometry vs from content'],
        ['Colour read', f"{round(js['colour_read_5class']['content']*100)}% vs {round(js['colour_read_5class']['geometry']*100)}%",
         'content vs geometry, nearest centre over 4 colours and maze view'],
    ]
    out_d = {}
    for key, ax in (('pc1', 0), ('pc2', 1)):
        h = {c: round(float(dn_s[lab == c][:, ax].mean() - maze[ax]), 3) for c in COLS}
        hmax = max(abs(v) for v in h.values())
        K = round(0.6 * ext / hmax, 3)
        out_d[key] = dict(
            model='Place split', pts=sv.round(3).tolist(), nxy=nxy.round(3).tolist(),
            pz=(dn[:, ax] - maze[ax]).round(3).tolist(), floor_var=js['sv_var'],
            places=places, edges=edges, height=h, base=0, GAP=0, K=K,
            zmax=round(max(h.values()) * K, 3) if max(h.values()) > 0 else round(hmax * K, 3),
            zlab=f"content PC{ax+1} {round(js['dino_var'][ax]*100)}%",
            shown=[[p, c] for p in names for c in COLS], tl=tl, n_trials=len(legs),
            facts=[['Floor', f"geometry {round(sum(js['sv_var'])*100)}%", 'of the walk on the head\'s first 2 axes'],
                   ['Height', f"content PC{ax+1} {round(js['dino_var'][ax]*100)}%",
                    f'raw DINOv2 CLS, from the mean maze view; drawn ×{K}'],
                   ['Screen heights', ' · '.join(f'{c} {v:+.1f}' for c, v in sorted(h.items(), key=lambda x: -x[1])),
                    f'maze views {dn[:, ax].std():.1f} spread around 0']] + facts_common,
            note=(f"The agent walked all 12 edges between H, A, B and C and reached the true place {js['true_at_target']}. "
                  "The floor is the fast level's geometry head (PCA of its latent), which lays the walk out like the maze. "
                  "The height is raw DINOv2 content: every maze view sits on the same level, and the screens stand apart from them. "
                  "A screen fills the whole view, so its content is the same wherever it is shown; its dots are drawn above the place where it was shown."))
    tpl = (Path(__file__).parent / 'split3d_template.html').read_text()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(tpl.replace('<<DATA>>', json.dumps(out_d, separators=(',', ':'))))
    print(out, len(tl), {k: (v['K'], v['height']) for k, v in out_d.items()})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
