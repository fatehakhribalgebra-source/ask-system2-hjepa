"""Raw DINOv2 CLS as the "what" in the matched world, with NO training and NO labels: 2-means on close looks at the ball or block.
-> results/pointmaze_ego/split/dino_what_matched.json"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.pointmaze_ego.eval_split import cue_looks, extra, kmeans2, purity
d = "data/pointmaze_ego/theirs_large_val"
F, g = np.load(ROOT / d / "dino_s14_g2.npy", mmap_mode="r"), extra(d)
looks, cue = cue_looks(g, [(i, 400) for i in range(0, len(F), 400)])
M = np.stack([F[q[0]:q[-1] + 1, :384].astype(np.float32).mean(0) for q in looks])
X = (M - M.mean(0)) / (M.std(0) + 1e-6)
D = np.linalg.norm(X[:, None] - X[None], axis=-1); np.fill_diagonal(D, np.inf)
out = dict(frames=len(F), n_looks=len(looks), n_ball=int((cue == 0).sum()), n_block=int((cue == 1).sum()),
           chance=float(max((cue == 0).mean(), (cue == 1).mean())), purity_2means_no_labels=purity(kmeans2(X), cue),
           nearest_look_same_object=float((cue[D.argmin(1)] == cue).mean()))
(ROOT / "results/pointmaze_ego/split/dino_what_matched.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
