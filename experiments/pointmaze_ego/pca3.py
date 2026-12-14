"""First three principal components of the Slow SVReg latents on first-person Medium (val), coloured by maze position.
python experiments/pointmaze_ego/pca3.py -> results/pointmaze_ego/split/pca3_medium.png"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import experiments.pointmaze_ego.train_paper_alone as A

runs = [("theirs_slow_lam1", "matched world, weight 1"), ("theirs_slow_lam10", "matched world, weight 10")]
va = A.Frames("data/pointmaze_ego/theirs_val")
xy = va.xy.reshape(-1, 2)
n = (xy - xy.min(0)) / np.ptp(xy, axis=0)
rgb = np.c_[n[:, 0], np.full(len(n), 0.25), n[:, 1]]
fig = plt.figure(figsize=(23, 5 * len(runs)))
for r, (k, nm) in enumerate(runs):
    st = torch.load(ROOT / f"checkpoints/pointmaze_split/{k}.pt", map_location="cuda", weights_only=False)
    m = A.KINDS[st["args"].get("impl", "ours")]("slow").cuda()
    m.load_state_dict(st["model"])
    pc, sh = A.top_pcs(A.lab.encode_eps(m, va, range(va.n)).cpu().numpy().reshape(-1, A.D))
    ax = fig.add_subplot(len(runs), 5, 5 * r + 1)
    ax.scatter(xy[:, 1], xy[:, 0], c=rgb, s=3)
    ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title(f"{nm}\nmaze (colour key)")
    for c, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        ax = fig.add_subplot(len(runs), 5, 5 * r + 2 + c)
        ax.scatter(pc[:, i], pc[:, j], c=rgb, s=3)
        ax.set_xlabel(f"PC{i + 1} ({100 * sh[i]:.0f}%)"); ax.set_ylabel(f"PC{j + 1} ({100 * sh[j]:.0f}%)")
        ax.set_title(f"PC{i + 1} / PC{j + 1}")
    ax = fig.add_subplot(len(runs), 5, 5 * r + 5, projection="3d")
    ax.scatter(*pc.T, c=rgb, s=2); ax.set_title("PC1 / PC2 / PC3"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
    print(k, "variance share PC1-3:", np.round(sh[:3], 3))
fig.tight_layout()
fig.savefig(ROOT / "results/pointmaze_ego/split/pca3_medium.png", dpi=85)
