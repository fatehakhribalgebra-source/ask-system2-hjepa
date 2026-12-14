"""Final checks (as eval_split.py) for the split models that read every 5th frame: the lab head (train_split_lab.py) and the
paper's encoder from scratch (train_split_paper.py, --kind paper). 14 Dec 2026.

Probes are fitted on 250 train episodes (20,000 states) and scored on all val states (8,000).
python experiments/pointmaze_ego/eval_split_lab.py --ckpt checkpoints/pointmaze_split/lab_sv10.pt [--kind lab|paper]
-> results/pointmaze_ego/split/<ckpt name>_final.json, <ckpt name>_pca.png
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--kind", default="lab", choices=("lab", "paper"))
ap.add_argument("--train", default="data/pointmaze_ego/large_obj_train")
ap.add_argument("--val", default="data/pointmaze_ego/large_obj_val")
ap.add_argument("--fit-eps", type=int, default=250)
if __name__ == "__main__":
    a = ap.parse_args()
    if a.kind == "paper":
        import experiments.pointmaze_ego.train_split_paper as tp     # sets the paper's latent sizes first
    import experiments.pointmaze_ego.train_split_lab as lab
    from experiments.pointmaze_ego.eval_split import (auc, cue_looks, extra, gauss_mi, kmeans2, logit, nearest_score,
                                                      path_rho, purity)
    from experiments.pointmaze_ego.diagnose_split import eta2
    from system2.slow_svreg import participation_ratio, ridge_r2

    S, T, n = lab.SKIP, lab.T, lab.D_SV
    sv, sig = slice(0, n), slice(n, None)
    rng = np.random.default_rng(0)
    st = torch.load(ROOT / a.ckpt, map_location="cuda", weights_only=False)
    model = (tp.PaperSplit() if a.kind == "paper" else lab.LabSplit()).cuda()
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["model"].items()})
    cls = tp.PixelSplit if a.kind == "paper" else lab.Split
    tr, va, maze = cls(a.train), cls(a.val), lab.Maze()
    fit = np.sort(np.random.default_rng(123).choice(tr.n, min(a.fit_eps, tr.n), replace=False))
    Ztr, Zva = (lab.encode_eps(model, s, e).cpu().numpy() for s, e in ((tr, fit), (va, range(va.n))))
    p = rng.permutation(len(fit) * T)                            # ridge_r2 picks alpha on the last 20 % of the rows
    f, v = Ztr.reshape(-1, Ztr.shape[-1])[p], Zva.reshape(-1, Zva.shape[-1])
    xf, xv = tr.xy[fit].reshape(-1, 2)[p], va.xy.reshape(-1, 2)
    ef, ev = tr.eating[fit].reshape(-1)[p] > 0, va.eating.reshape(-1) > 0
    yaw, cells = va.yaw.reshape(-1), maze.cells(xv)
    rho = lambda z: path_rho(z, cells, maze, n_pairs=200000)
    r2 = lambda s: float(np.mean(ridge_r2(f[:, s], xf, v[:, s], xv)))
    out = dict(ckpt=a.ckpt, kind=a.kind, step=int(st["step"]), lam_sv=float(st["lam_sv"]), val_states=len(v), fit_states=len(f))
    out["map"] = dict(xy_r2_sv=r2(sv), path_rho_sv=rho(v[:, sv]))
    out["dims"] = dict(size_per_half=n, PR_sv=participation_ratio(v[:, sv]), PR_sig=participation_ratio(v[:, sig]))
    out["food"] = dict(n_val_eating=int(ev.sum()), n_val_driving=int((~ev).sum()),
                       auc_sig_linear=auc(logit(f[:, sig], ef.astype(float), v[:, sig]), ev),
                       auc_sig_nearest=auc(nearest_score(v[:, sig], f[~ef][:, sig], f[ef][:, sig], "cuda"), ev),
                       auc_sv_linear=auc(logit(f[:, sv], ef.astype(float), v[:, sv]), ev))

    # cue looks: found on all frames as in eval_split, then the states (every 5th frame) inside each look are averaged
    frames = lambda nep: [(e * T * S, T * S) for e in range(nep)]
    (ltr, ctr), (lva, cva) = (cue_looks(extra(d), frames(s.n)) for d, s in ((a.train, tr), (a.val, va)))
    state = lambda look: look[look % S == 0] // S
    col = {int(e): i for i, e in enumerate(fit)}
    k = [i for i, look in enumerate(ltr) if look[0] // (T * S) in col]
    mtr = np.stack([Ztr[col[ltr[i][0] // (T * S)]][state(ltr[i]) % T].mean(0) for i in k])
    ctr = ctr[k]
    mva = np.stack([v[state(look)].mean(0) for look in lva])
    acc = lambda s, y: float(np.mean([((s > 0) == (y == 1))[y == c].mean() for c in (0, 1)]))
    out["cue"] = dict(n_looks_val=len(lva), n_A=int((cva == 0).sum()), n_B=int((cva == 1).sum()), n_looks_train=len(k),
                      chance_purity=float(max((cva == 0).mean(), (cva == 1).mean())),
                      purity_sig=purity(kmeans2(mva[:, sig]), cva),
                      linear_balanced_acc_sig=acc(logit(mtr[:, sig], ctr, mva[:, sig]), cva))
    rows = [gauss_mi(v[:, sv], v[rng.permutation(len(v))][:, sig]) for _ in range(20)]
    swap = [gauss_mi(v[:, sv], np.roll(Zva, int(rng.integers(1, va.n)), 0).reshape(len(v), -1)[:, sig]) for _ in range(20)]
    out["mi"] = dict(gaussian_nats=gauss_mi(v[:, sv], v[:, sig]), nats_with_training_ridge=gauss_mi(v[:, sv], v[:, sig], ridge=1e-3), shuffled_rows_mean=float(np.mean(rows)),
                     swapped_episodes_mean=float(np.mean(swap)), n_shuffles=20, states=len(v))
    out["leaks"] = dict(xy_r2_sig=r2(sig), path_rho_sig=rho(v[:, sig]),
                        cue_linear_balanced_acc_sv=acc(logit(mtr[:, sv], ctr, mva[:, sv]), cva),
                        cue_purity_sv=purity(kmeans2(mva[:, sv]), cva))
    X = v[:, sv] - v[:, sv].mean(0)
    w, V = np.linalg.eigh(np.cov(X.T))
    pc, share = X @ V[:, ::-1][:, :3], w[::-1] / w.sum()
    hb = ((yaw + np.pi) / (2 * np.pi) * 16).astype(int) % 16
    out["top_pcs_sv"] = [dict(var_share=float(share[q]), by_heading16=eta2(pc[:, q], hb), by_cell=eta2(pc[:, q], cells)) for q in range(3)]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xn = (xv - xv.min(0)) / np.ptp(xv, axis=0)
    rgb = np.c_[xn[:, 0], np.full(len(xn), 0.25), xn[:, 1]]
    fig, ax = plt.subplots(1, 5, figsize=(24, 4.8))
    ax[0].scatter(xv[:, 1], xv[:, 0], c=rgb, s=4)
    ax[0].set_title("maze position (colour key)")
    ax[1].scatter(pc[:, 0], pc[:, 1], c=rgb, s=4)
    ax[1].set_title("z_sv: PC1 / PC2, coloured by maze position")
    for q, i in ((0, 2), (1, 3)):
        m = ax[i].scatter(xv[:, 1], xv[:, 0], c=pc[:, q], s=4, cmap="viridis")
        plt.colorbar(m, ax=ax[i], fraction=0.04)
        ax[i].set_title(f"maze coloured by PC{q + 1}")
    ax[4].plot(np.arange(1, 21), share[:20], "o-")
    ax[4].set_title("variance share of the first 20 PCs")
    for i in (0, 2, 3):
        ax[i].set_aspect("equal")
        ax[i].invert_yaxis()
    fig.suptitle(f"{Path(a.ckpt).stem}, step {out['step']}: xy R2 {out['map']['xy_r2_sv']:.3f}, path rho "
                 f"{out['map']['path_rho_sv']:.3f}, PR {out['dims']['PR_sv']:.1f}")
    fig.tight_layout()
    res = ROOT / "results/pointmaze_ego/split"
    fig.savefig(res / f"{Path(a.ckpt).stem}_pca.png", dpi=110)
    (res / f"{Path(a.ckpt).stem}_final.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
