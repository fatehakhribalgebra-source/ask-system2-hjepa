"""Are the frozen DINOv2 features good enough to be the "what"? No training: probes on the raw features, Large with objects.
WHERE = a Slow SVReg head (trained separately), WHAT = DINOv2 as it is. 14 Dec 2026.
python experiments/pointmaze_ego/dino_what.py -> results/pointmaze_ego/split/dino_what.json"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.pointmaze_ego.eval_split import auc, cue_looks, extra, kmeans2, logit, purity
from system2.slow_svreg import ridge_r2

NAME = sys.argv[1] if len(sys.argv) > 1 else "large_obj"
TR, VA = f"data/pointmaze_ego/{NAME}_train", f"data/pointmaze_ego/{NAME}_val"
F = {d: np.load(ROOT / d / "dino_s14_g2.npy", mmap_mode="r") for d in (TR, VA)}
g = {d: extra(d) for d in (TR, VA)}
rng = np.random.default_rng(0)
eps = lambda d: [(i, 400) for i in range(0, len(F[d]), 400)]
(lt, ct), (lv, cv) = (cue_looks(g[d], eps(d)) for d in (TR, VA))
mean = lambda d, L: np.stack([F[d][q[0]:q[-1] + 1].astype(np.float32).mean(0) for q in L])
Mt, Mv = mean(TR, lt), mean(VA, lv)
et = np.flatnonzero(g[TR]["eating"] > 0)
idx = np.sort(np.r_[rng.permutation(et)[:5000], rng.permutation(np.flatnonzero(g[TR]["eating"] == 0))[:15000]])
iv = np.arange(0, len(F[VA]), 2)
Xt, Xv, yt, yv = F[TR][idx].astype(np.float32), F[VA][iv].astype(np.float32), g[TR]["eating"][idx], g[VA]["eating"][iv] > 0
ir = np.sort(rng.permutation(len(F[TR]))[:20000])
p = rng.permutation(len(ir))
Rt = F[TR][ir].astype(np.float32)[p]
xt = g[TR]["xy"][ir][p]
out = dict(n_looks_train=len(lt), n_looks_val=len(lv), chance_purity=float(max((cv == 0).mean(), (cv == 1).mean())))
for nm, s in (("cls_384", slice(0, 384)), ("cls_plus_2x2_grid_1920", slice(0, 1920))):
    sc = logit(Mt[:, s], ct, Mv[:, s])
    mu, sd = Mt[:, s].mean(0), Mt[:, s].std(0) + 1e-6
    out[nm] = dict(cue_linear_balanced_acc=float(np.mean([((sc > 0) == (cv == 1))[cv == c].mean() for c in (0, 1)])),
                   cue_purity_kmeans_no_labels=purity(kmeans2((Mv[:, s] - mu) / sd), cv),
                   food_auc_linear=auc(logit(Xt[:, s], yt, Xv[:, s]), yv),
                   xy_r2=float(np.mean(ridge_r2(Rt[:, s], xt, Xv[:, s], g[VA]["xy"][iv]))))
(ROOT / "results/pointmaze_ego/split" / ("dino_what.json" if NAME == "large_obj" else f"dino_what_{NAME}.json")).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
