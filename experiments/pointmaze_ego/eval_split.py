"""Final checks of the split world model (train_split.py) on the held-out val episodes. 14 Dec 2026.

z = [z_sv (192) | z_sig (192)]. Every probe is fitted on TRAIN frames and scored on VAL frames.
  map       ridge xy R^2 and Spearman(latent distance, maze BFS path distance), from z_sv
  dims      participation ratio of each half
  food      AUC for eating vs driving (= every non-eating frame), from z_sig: linear probe, and the nearest-exemplar
            score (min distance to walking latents - min distance to eating latents).
            The eating flag of the proprio is hidden from the model (train_split.load_split), so this comes from the
            image and from standing still.
  cue       purity of k-means (k = 2) on z_sig at cue looks. A look = >= 5 consecutive frames with exactly one cue in
            view, < 0.75 m away and within 25 degrees of straight ahead, food not in view, not eating; one mean latent
            per look. Chance = the share of the more common cue.
  MI        Gaussian mutual information between the halves, -1/2 log det of the correlation blocks, on val frames;
            floors: val rows shuffled, and whole episodes swapped (keeps the within-episode correlation)
  leaks     xy from z_sig (ridge), cue identity from z_sv at looks (linear probe and k-means purity)
  figure    PCA map of z_sv

python experiments/pointmaze_ego/eval_split.py --ckpt checkpoints/pointmaze_split/split_sv10.pt
-> results/pointmaze_ego/split/<ckpt name>_final.json, <ckpt name>_pca.png
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np
import torch
from scipy.stats import rankdata

from experiments.pointmaze_ego.train_split import D_SV, Maze, SplitL1, encode_all, load_split, path_rho
from system2.slow_svreg import participation_ratio, ridge_r2


def auc(score, label):
    r = rankdata(score)
    pos = np.asarray(label) > 0.5
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def extra(d, keys=("visible", "obj_xy", "yaw", "xy", "eating")):
    """ground-truth columns the training loader does not read, in the same frame order."""
    out = {k: [] for k in keys}
    meta = json.load(open(ROOT / d / "dino_s14_g2.json"))
    for s, n in zip(meta["shards"], meta["sizes"]):
        with h5py.File(ROOT / d / s, "r") as h:
            for k in keys:
                out[k].append(h[k][:n])
    return {k: np.concatenate(v) for k, v in out.items()}


def cue_looks(g, eps, min_len=5, near=0.75, ahead=np.radians(25)):
    """-> list of frame-index arrays, and the cue of each (0 = A ball, 1 = B block)."""
    rel = g["obj_xy"][:, :2] - g["xy"][:, None]
    dist = np.linalg.norm(rel, axis=-1)
    ang = (np.arctan2(rel[..., 1], rel[..., 0]) - g["yaw"][:, None] + np.pi) % (2 * np.pi) - np.pi
    vis = g["visible"] > 0
    ok = vis[:, :2] & (dist < near) & (np.abs(ang) < ahead) & (vis.sum(1) == 1)[:, None] & (g["eating"] == 0)[:, None]
    lab = np.where(ok[:, 0], 0, np.where(ok[:, 1], 1, -1))
    looks, cues = [], []
    for o, ln in eps:
        x = lab[o:o + ln]
        cut = np.flatnonzero(np.diff(x)) + 1
        for seg in np.split(np.arange(o, o + ln), cut):
            if lab[seg[0]] >= 0 and len(seg) >= min_len:
                looks.append(seg)
                cues.append(int(lab[seg[0]]))
    return looks, np.array(cues)


def kmeans2(x, seed=0, restarts=50, iters=100):
    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    for _ in range(restarts):
        c = x[rng.choice(len(x), 2, replace=False)]
        for _ in range(iters):
            d = ((x[:, None] - c[None]) ** 2).sum(-1)
            k = d.argmin(1)
            new = np.stack([x[k == j].mean(0) if (k == j).any() else c[j] for j in range(2)])
            if np.allclose(new, c):
                break
            c = new
        inertia = d.min(1).sum()
        if inertia < best[0]:
            best = (inertia, k)
    return best[1]


def purity(k, y):
    return float(sum(max((y[k == j] == 0).sum(), (y[k == j] == 1).sum()) for j in (0, 1)) / len(y))


def logit(Xtr, ytr, Xte, l2=1e-2):
    """class-balanced logistic probe, LBFGS; returns scores on Xte."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    X = torch.tensor((Xtr - mu) / sd, dtype=torch.float64)
    y = torch.tensor(ytr, dtype=torch.float64)
    w = torch.zeros(X.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    sw = torch.where(y > 0.5, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(X @ w[:-1] + w[-1], y, weight=sw)
        loss = bce + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = w.detach().numpy()
    return (Xte - mu) / sd @ w[:-1] + w[-1]


def gauss_mi(a, b, ridge=1e-6):
    """nats; on correlation matrices, so the ridge does not depend on the scale of a dimension."""
    d = a.shape[1]
    C = np.corrcoef(np.concatenate([a, b], 1).astype(np.float64).T) + ridge * np.eye(d + b.shape[1])
    ld = lambda M: np.linalg.slogdet(M)[1]
    return float(0.5 * (ld(C[:d, :d]) + ld(C[d:, d:]) - ld(C)))


@torch.no_grad()
def nearest_score(x, walk, eat, dv):
    x, walk, eat = (torch.from_numpy(v).to(dv) for v in (x, walk, eat))
    return torch.cat([torch.cdist(c, walk).min(1)[0] - torch.cdist(c, eat).min(1)[0] for c in x.split(2048)]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", default="data/pointmaze_ego/large_obj_train")
    ap.add_argument("--val", default="data/pointmaze_ego/large_obj_val")
    ap.add_argument("--n-fit", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dv = "cuda"
    rng = np.random.default_rng(a.seed)
    ck = torch.load(ROOT / a.ckpt, map_location=dv, weights_only=False)
    model = SplitL1().to(dv)
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    model.eval()
    tr, va = load_split(a.train, dv), load_split(a.val, dv)
    gtr, gva = extra(a.train), extra(a.val)
    assert np.allclose(gva["xy"], va["np"]["xy"]) and np.allclose(gtr["xy"], tr["np"]["xy"])
    maze = Maze()
    enc = lambda split, idx: encode_all(model, split, torch.from_numpy(np.asarray(idx)).to(dv)).cpu().numpy()

    zva = enc(va, np.arange(len(va["feats"])))
    fit = rng.permutation(len(tr["feats"]))[:a.n_fit]
    ztr = enc(tr, fit)
    sv, sig = slice(0, D_SV), slice(D_SV, None)
    xy_tr, xy_va = tr["np"]["xy"][fit], va["np"]["xy"]
    cells = maze.cells(xy_va)
    out = dict(ckpt=a.ckpt, step=int(ck["step"]), lam_sv=float(ck["lam_sv"]), val_frames=len(zva), fit_frames=len(fit))
    r2v, r2g = ridge_r2(ztr[:, sv], xy_tr, zva[:, sv], xy_va), ridge_r2(ztr[:, sig], xy_tr, zva[:, sig], xy_va)
    out["map"] = dict(xy_r2_sv=float(r2v.mean()), xy_r2_sv_per_axis=r2v.tolist(),
                      path_rho_sv=path_rho(zva[:, sv], cells, maze, n_pairs=200000))
    out["dims"] = dict(PR_sv=participation_ratio(zva[:, sv]), PR_sig=participation_ratio(zva[:, sig]),
                       std_sv_mean=float(zva[:, sv].std(0).mean()), std_sig_mean=float(zva[:, sig].std(0).mean()))

    # ---- food: eating vs driving
    eat_tr, eat_va = np.flatnonzero(tr["np"]["eating"] > 0), va["np"]["eating"] > 0
    walk_tr = np.flatnonzero(tr["np"]["eating"] == 0)
    ie, iw = rng.permutation(eat_tr)[:10000], rng.permutation(walk_tr)[:30000]
    ids, y = np.concatenate([ie, iw]), np.r_[np.ones(len(ie)), np.zeros(len(iw))]
    zf = enc(tr, ids)
    food = dict(n_val_eating=int(eat_va.sum()), n_val_driving=int((~eat_va).sum()),
                auc_sig_linear=auc(logit(zf[:, sig], y, zva[:, sig]), eat_va),
                auc_sig_nearest=auc(nearest_score(zva[:, sig], zf[y == 0][:, sig], zf[y == 1][:, sig], dv), eat_va),
                auc_sv_linear=auc(logit(zf[:, sv], y, zva[:, sv]), eat_va))
    out["food"] = food

    # ---- cue looks
    ltr, ctr = cue_looks(gtr, tr["eps"])
    lva, cva = cue_looks(gva, va["eps"])
    mean_look = lambda split, looks: np.stack([enc(split, s).mean(0) for s in looks])
    sub = rng.permutation(len(ltr))[:4000]
    ltr, ctr = [ltr[i] for i in sub], ctr[sub]
    mtr, mva = mean_look(tr, ltr), mean_look(va, lva)
    acc = lambda s, lab: float((((s > 0) == (lab == 1))[lab == 0].mean() + ((s > 0) == (lab == 1))[lab == 1].mean()) / 2)
    out["cue"] = dict(n_looks_val=len(lva), n_A=int((cva == 0).sum()), n_B=int((cva == 1).sum()), n_looks_train=len(ltr),
                      chance_purity=float(max((cva == 0).mean(), (cva == 1).mean())),
                      purity_sig=purity(kmeans2(mva[:, sig]), cva),
                      linear_balanced_acc_sig=acc(logit(mtr[:, sig], ctr, mva[:, sig]), cva),
                      linear_auc_sig=auc(logit(mtr[:, sig], ctr, mva[:, sig]), cva))

    # ---- mutual information between the halves
    ep = [np.arange(o, o + ln) for o, ln in va["eps"]]
    rows, blocks = [], []
    for i in range(20):
        rows.append(gauss_mi(zva[:, sv], zva[rng.permutation(len(zva))][:, sig]))
        shift = int(rng.integers(1, len(ep)))
        pi = np.concatenate([ep[(j + shift) % len(ep)] for j in range(len(ep))])
        blocks.append(gauss_mi(zva[np.concatenate(ep)][:, sv], zva[pi][:, sig]))
    out["mi"] = dict(gaussian_nats=gauss_mi(zva[:, sv], zva[:, sig]), shuffled_rows_mean=float(np.mean(rows)),
                     shuffled_rows_max=float(np.max(rows)), swapped_episodes_mean=float(np.mean(blocks)),
                     swapped_episodes_max=float(np.max(blocks)), n_shuffles=20, frames=len(zva))

    # ---- leaks
    out["leaks"] = dict(xy_r2_sig=float(r2g.mean()), path_rho_sig=path_rho(zva[:, sig], cells, maze, n_pairs=200000),
                        cue_linear_balanced_acc_sv=acc(logit(mtr[:, sv], ctr, mva[:, sv]), cva),
                        cue_linear_auc_sv=auc(logit(mtr[:, sv], ctr, mva[:, sv]), cva),
                        cue_purity_sv=purity(kmeans2(mva[:, sv]), cva))

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X = zva[:, sv] - zva[:, sv].mean(0)
    ev, V = np.linalg.eigh(np.cov(X.T))
    order = ev.argsort()[::-1]
    pc, share = X @ V[:, order[:3]], ev[order] / ev.sum()
    show = rng.permutation(len(X))[:12000]
    xn = (xy_va - xy_va.min(0)) / np.ptp(xy_va, axis=0)
    rgb = np.c_[xn[:, 0], 0.25 + 0 * xn[:, 0], xn[:, 1]]
    lo, hi = np.percentile(pc, 2, 0), np.percentile(pc, 98, 0)
    pcol = np.clip((pc - lo) / (hi - lo), 0, 1)
    fig, ax = plt.subplots(1, 5, figsize=(24, 4.8))
    ax[0].scatter(xy_va[show, 1], xy_va[show, 0], c=rgb[show], s=3)
    ax[0].set_title("maze position (colour key)")
    ax[1].scatter(pc[show, 0], pc[show, 1], c=rgb[show], s=3)
    ax[1].set_title("z_sv: PC1 / PC2, coloured by maze position")
    ax[2].scatter(xy_va[show, 1], xy_va[show, 0], c=pcol[show], s=3)
    ax[2].set_title("maze coloured by PC1-3 (red, green, blue)")
    sc = ax[3].scatter(xy_va[show, 1], xy_va[show, 0], c=pc[show, 0], s=3, cmap="viridis")
    plt.colorbar(sc, ax=ax[3], fraction=0.04)
    ax[3].set_title("maze coloured by PC1")
    ax[4].plot(np.arange(1, 21), share[:20], "o-")
    ax[4].set_title("variance share of the first 20 PCs")
    ax[4].set_xlabel("PC")
    for i in (0, 2, 3):
        ax[i].set_aspect("equal")
        ax[i].invert_yaxis()
    fig.suptitle(f"{Path(a.ckpt).stem}, step {out['step']}: xy R2 {out['map']['xy_r2_sv']:.3f}, "
                 f"path rho {out['map']['path_rho_sv']:.3f}, PR {out['dims']['PR_sv']:.1f}")
    fig.tight_layout()
    res = ROOT / "results" / "pointmaze_ego" / "split"
    fig.savefig(res / f"{Path(a.ckpt).stem}_pca.png", dpi=110)
    out["dims"]["var_share_first5_sv"] = share[:5].tolist()
    (res / f"{Path(a.ckpt).stem}_final.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
