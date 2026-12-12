# Copied from experiments/pointmaze_ts/dream_sides.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Local dreams for the explorer (4 Dec 2026): from the middle of every free cell, is each of the 4 sides open? As dream_maps.py 'local', but from the true
middle of the corridor (-0.2). Rule (dream -> probability) fitted on 100 TRAINING mazes; saved for the 40 unseen random mazes and those 100.
python experiments/pointmaze_ts/dream_sides.py -> results/pointmaze_ts/explore/sides.npz (log odds [maze, x, y, side], nan = no such side), sides.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from experiments.pointmaze_ts.dream_maps import DATA, DIRS, ROOT, Dreamer, cell_map, feats, fit_rule, inner, mark, render

O = ROOT / "results" / "pointmaze_ts" / "explore"; O.mkdir(parents=True, exist_ok=True)
tr, te = np.load(DATA / "train.npz"), np.load(DATA / "test.npz"); ci = np.arange(900, 1000); ti = np.array([i for i, n in enumerate(te["names"]) if str(n).startswith("rand")])
S = {"fit": (tr["walls"][ci], tr["bg"][ci]), "unseen": (te["walls"][ti], te["bg"][ti])}; base = float((~tr["walls"][:900, 1:7, 1:7]).mean())
P = {k: render(w, b, mid=-0.2) for k, (w, b) in S.items()}; D = Dreamer(ROOT / "checkpoints" / "ts_many" / "long_f05.pt"); D.fit_reader(); R = {k: [D.local(b, p) for b, p in zip(S[k][1], P[k])] for k in S}
w = fit_rule(np.concatenate([feats(r) for r in R["fit"]]), np.concatenate([[float(not m[tuple(x[0])]) for x in r] for r, m in zip(R["fit"], S["fit"][0])])); out, res = {}, dict(rule=w.round(3).tolist(), base=round(base, 4))
for k in S:
    L = np.full((len(R[k]), 8, 8, 4), np.nan, np.float32)
    for i, (r, p) in enumerate(zip(R[k], P[k])):
        l, n = np.clip(feats(r) @ w, -6, 6), 0
        for c in p:
            for j, d in enumerate(DIRS):
                if inner(np.add(c, d)):
                    L[i][c][j] = l[n]; n += 1
        assert n == len(l)
    out[k], out[f"{k}_walls"] = L, S[k][0]; ok, conf = [], []
    for i, m in enumerate(S[k][0]):
        for c in np.argwhere(~m):
            for j, d in enumerate(DIRS):
                if np.isfinite(L[i][tuple(c)][j]):
                    ok.append((L[i][tuple(c)][j] > 0) == (not m[tuple(c + d)])); conf.append(abs(L[i][tuple(c)][j]) > np.log(9))
    ok, conf = np.array(ok), np.array(conf); res[k] = dict(one_side=dict(n=len(ok), right=round(float(ok.mean()), 3), sure=round(float(conf.mean()), 3), sure_but_wrong=round(float((~ok)[conf].mean()), 4)), whole_map=mark(np.array([cell_map(r, w, base)[0] for r in R[k]]), S[k][0]))
out["wall_counts"] = np.bincount(tr["walls"][:900, 1:7, 1:7].sum((1, 2)), minlength=37); np.savez_compressed(O / "sides.npz", base=base, **out); (O / "sides.json").write_text(json.dumps(res, indent=1)); print("RESULT", json.dumps(res))
