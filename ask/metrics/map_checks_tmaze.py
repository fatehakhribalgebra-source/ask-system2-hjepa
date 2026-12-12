# Copied from tools/map_checks_tmaze.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Content-Geometry map checks (Ren et al. 2026) on the T-maze H-JEPA, per level, for z_sv, z_sig and the whole z.

Same metrics as the project's earlier runs (ask/worldmodel/slow_svreg.py and experiments/antmaze/joint/train_ant_joint.py
map_checks, branch antmaze-resnet-2026-12-09):
  xy_r2  ridge latent -> xy, fit on train episodes, scored on validation episodes          (geometry: position readable)
  rho    Spearman of latent L2 vs true xy L2 over random validation frame pairs          (cost-to-goal geometry)
  J      path length / path length after a 9-step moving average, per validation episode (1 = smooth map)
  PR     participation ratio of the latent covariance                                      (effective dimension)
Content readouts (logistic regression, fit on train episodes, balanced accuracy on validation):
  eat    eating vs not; ring  grey ring (wrong arm) vs not; place  H/C/A/B (frames at a place);
  cue    red vs amber, T-maze frames after the ant has been at C (the remembered cue).
CPU only (safe while training uses the GPU). Episodes are encoded densely in consecutive 200-env-step clips that are
joined per episode; level-l steps are every 5 * 2^(l-1) env steps.
  .venv-hjepa\\Scripts\\python.exe tools\\map_checks_tmaze.py --ckpt <...object.ckpt> --tag epoch1
"""
import argparse, json, os, sys
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "H-JEPA" / "h_jepa"))
sys.path.insert(0, str(REPO / "H-JEPA"))
import stable_worldmodel as swm  # noqa: E402
from data import ZNorm  # noqa: E402

IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
FS = 5


# ---- metrics, as in ask/worldmodel/slow_svreg.py (antmaze-resnet-2026-12-09)
def jaggedness(z, win=9):
    if len(z) <= win + 1:
        return float("nan")
    c = np.cumsum(np.vstack([np.zeros((1, z.shape[1])), z.astype(np.float64)]), 0)
    zs = (c[win:] - c[:-win]) / win
    return float(np.linalg.norm(np.diff(z, axis=0), axis=1).sum() / (np.linalg.norm(np.diff(zs, axis=0), axis=1).sum() + 1e-9))


def participation_ratio(z):
    x = (z - z.mean(0)).astype(np.float64)
    G = x.T @ x if x.shape[1] <= x.shape[0] else x @ x.T
    return float(np.trace(G) ** 2 / ((G ** 2).sum() + 1e-12))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def cost_to_goal_rho(z, s, n_pairs=20000, seed=0):
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(z), n_pairs), rng.integers(0, len(z), n_pairs)
    return spearman(np.linalg.norm(z[i] - z[j], axis=1), np.linalg.norm(s[i] - s[j], axis=1))


def ridge_r2(zf, yf, zt, yt, alpha=1.0):
    mu, sd = zf.mean(0), zf.std(0) + 1e-6
    A = (zf - mu) / sd
    W = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (yf - yf.mean(0)))
    p = ((zt - mu) / sd) @ W + yf.mean(0)
    return float(1 - ((p - yt) ** 2).sum() / ((yt - yt.mean(0)) ** 2).sum())


def content_acc(zf, yf, zt, yt):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    if len(np.unique(yf)) < 2 or len(np.unique(yt)) < 2:
        return float("nan")
    mu, sd = zf.mean(0), zf.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit((zf - mu) / sd, yf)
    return float(balanced_accuracy_score(yt, clf.predict((zt - mu) / sd)))


# ---- encoding
def encode_set(model, zn, home, name, n_eps, frames):
    up = dict(frameskip=2, num_steps=4, window_size=1)
    ds = swm.data.HDF5Dataset(name=name, cache_dir=home,
                              keys_to_load=["pixels", "action", "xy", "qpos", "qvel", "proprio"],
                              keys_to_cache=["action", "xy", "qpos", "qvel"],
                              keys_to_merge={"proprio": [{"key": "qpos", "start": 2}, "qvel"]},
                              level1=dict(frameskip=FS, num_steps=frames, window_size=1), level2=up, level3=up)
    clips = {}
    for i, (ep, start) in enumerate(ds.clip_indices):
        if start % (frames * FS) == 0:
            clips.setdefault(ep, []).append((start, i))
    eps = sorted(clips)[:n_eps]
    with h5py.File(Path(home) / f"{name}.h5", "r") as f:
        lab = {k: f[k][:] for k in ("xy", "eating", "wrong", "place", "cue_id", "ep_game")}
    out = []           # per episode: {L: (z, rows)}
    with torch.no_grad():
        for ep in eps:
            per = {L: ([], []) for L in (1, 2, 3)}
            for start, i in sorted(clips[ep]):
                s = ds[i]
                batch = {"pixels_level1": s["pixels_level1"][None].float().div(255.0).sub(IM_MEAN).div(IM_STD),
                         "proprio_level1": zn["proprio"](s["proprio_level1"])[None],
                         "action_level1": zn["action"](s["action_level1"].reshape(frames, FS, -1)).reshape(1, frames, -1)}
                o = model.encode_hierarchical(batch, sparse_level1_encode=False)
                for L in (1, 2, 3):
                    z = o[f"embed_{L}"][0].numpy()
                    st = FS * 2 ** (L - 1)
                    per[L][0].append(z)
                    per[L][1].append(ds.offsets[ep] + start + st * np.arange(len(z)))
            out.append({L: (np.concatenate(per[L][0]), np.concatenate(per[L][1])) for L in (1, 2, 3)})
    print(f"{name}: {len(eps)} episodes encoded")
    return out, lab


def figures(a, test, lab, cell=1.0, n_walks=4):
    """maps_<tag>.png: per level, z_sv PC1/PC2 and z_sig PC1 (cell means, 1 m cells) painted over the maze floor.
    walks_<tag>.png: validation walks, the real xy path and the z_sv path (PC1-PC2 of that level) side by side,
    coloured by time (dark = start)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out_dir)
    fig, ax = plt.subplots(3, 3, figsize=(10, 10))
    pcs = {}
    for L in (1, 2, 3):
        z = np.concatenate([e[L][0] for e in test])
        xy = lab["xy"][np.concatenate([e[L][1] for e in test])]
        for c, (part, sl, k) in enumerate((("z_sv", slice(0, a.sv_dim), 0), ("z_sv", slice(0, a.sv_dim), 1),
                                           ("z_sig", slice(a.sv_dim, None), 0))):
            x = z[:, sl] - z[:, sl].mean(0)
            V = np.linalg.svd(x, full_matrices=False)[2]
            pcs[(L, part)] = (z[:, sl].mean(0), V[:2])
            p = x @ V[k]
            ij = np.floor((xy + 2.0) / cell).astype(int)
            keys, inv = np.unique(ij, axis=0, return_inverse=True)
            inv = inv.ravel()
            m = np.bincount(inv, p) / np.bincount(inv)
            axx = ax[L - 1, c]
            sc = axx.scatter(keys[:, 0] * cell - 2.0, keys[:, 1] * cell - 2.0, c=m, cmap="viridis", marker="s", s=22)
            axx.set_title(f"L{L} {part} PC{k + 1}", fontsize=9)
            axx.set_aspect("equal"); axx.set_xticks([]); axx.set_yticks([])
            plt.colorbar(sc, ax=axx, fraction=0.04)
    fig.suptitle(f"place -> latent maps ({a.tag}): cell-mean principal component over the maze floor")
    fig.tight_layout(); fig.savefig(out / f"maps_{a.tag}.png", dpi=90); plt.close(fig)

    longest = sorted(range(len(test)), key=lambda i: -len(test[i][1][0]))[:n_walks]
    fig, ax = plt.subplots(n_walks, 4, figsize=(12, 3 * n_walks))
    for r, i in enumerate(longest):
        e = test[i]
        xy = lab["xy"][e[1][1]]
        t = np.linspace(0, 1, len(xy))
        ax[r, 0].scatter(xy[:, 0], xy[:, 1], c=t, cmap="plasma", s=6); ax[r, 0].plot(xy[:, 0], xy[:, 1], lw=.5, c="k")
        ax[r, 0].set_title(f"walk {i}: real xy ({len(xy) * 5} env steps)", fontsize=8)
        for L in (1, 2, 3):
            mu, V = pcs[(L, "z_sv")]
            q = (e[L][0][:, : a.sv_dim] - mu) @ V.T
            tt = np.linspace(0, 1, len(q))
            ax[r, L].scatter(q[:, 0], q[:, 1], c=tt, cmap="plasma", s=6); ax[r, L].plot(q[:, 0], q[:, 1], lw=.5, c="k")
            ax[r, L].set_title(f"L{L} z_sv (PC1, PC2), J {jaggedness(e[L][0][:, : a.sv_dim]):.1f}", fontsize=8)
        for c in range(4):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    ax[0, 0].text(0, 1.25, f"J (1 = smooth): real path {jaggedness(lab['xy'][test[longest[0]][1][1]]):.1f} for walk "
                  f"{longest[0]}", transform=ax[0, 0].transAxes, fontsize=8)
    fig.suptitle(f"ant walks ({a.tag}): real path vs the z_sv path at each level, colour = time (dark = start)")
    fig.tight_layout(); fig.savefig(out / f"walks_{a.tag}.png", dpi=90); plt.close(fig)
    print("wrote", out / f"maps_{a.tag}.png", out / f"walks_{a.tag}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", default="tmaze_cue_food_64_val")
    ap.add_argument("--train", default="tmaze_cue_food_64")
    ap.add_argument("--val-episodes", type=int, default=100)
    ap.add_argument("--train-episodes", type=int, default=200)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--sv-dim", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-dir", default="results/train_tmaze")
    ap.add_argument("--tag", default="epoch1")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    home = os.environ.get("HJEPA_HOME", str(Path.home() / "hjepa_home"))
    model = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = getattr(model, "model", model).float().eval()
    for j in model.jepas:
        j.target_length = None
    norm = torch.load(Path(a.ckpt).parent / "normalizer.pt", map_location="cpu", weights_only=False)["stats"]
    zn = {k: ZNorm(torch.from_numpy(np.asarray(norm[k]["mean"])).float(),
                   torch.from_numpy(np.asarray(norm[k]["std"])).float()) for k in ("action", "proprio")}
    fit, labf = encode_set(model, zn, home, a.train, a.train_episodes, a.frames)
    test, labt = encode_set(model, zn, home, a.val, a.val_episodes, a.frames)

    def stack(eps, lab, L, part):
        z = np.concatenate([e[L][0] for e in eps])
        rows = np.concatenate([e[L][1] for e in eps])
        z = z[:, : a.sv_dim] if part == "z_sv" else z[:, a.sv_dim:] if part == "z_sig" else z
        return z, {k: v[rows] for k, v in lab.items()}, rows

    def seen_c(eps, lab, L):     # T-maze frames after the ant has been at C (place index 1) in that episode
        m = []
        for e in eps:
            r = e[L][1]
            at_c = np.cumsum(lab["place"][r] == 1) > 0
            m.append(at_c & (lab["ep_game"][r] == 0))
        return np.concatenate(m)

    res = {}
    hdr = f"{'lvl':>3} {'latent':>6} {'xy_r2':>6} {'rho':>6} {'J':>6} {'PR':>6} | {'eat':>5} {'ring':>5} {'place':>5} {'cue':>5}"
    print(hdr + "   (J: 1 = smooth; content: balanced accuracy, 0.5 = chance, place 0.25)")
    for L in (1, 2, 3):
        for part in ("z_sv", "z_sig", "z"):
            zf, lf, _ = stack(fit, labf, L, part)
            zt, lt, _ = stack(test, labt, L, part)
            Js = [jaggedness(e[L][0][:, : a.sv_dim] if part == "z_sv" else e[L][0][:, a.sv_dim:] if part == "z_sig"
                             else e[L][0]) for e in test]
            pf, pt = lf["place"] >= 0, lt["place"] >= 0
            cf, ct = seen_c(fit, labf, L), seen_c(test, labt, L)
            r = dict(xy_r2=ridge_r2(zf, lf["xy"], zt, lt["xy"]), rho=cost_to_goal_rho(zt, lt["xy"]),
                     J=float(np.nanmean(Js)), PR=participation_ratio(zt),
                     eat=content_acc(zf, lf["eating"], zt, lt["eating"]),
                     ring=content_acc(zf, lf["wrong"], zt, lt["wrong"]),
                     place=content_acc(zf[pf], lf["place"][pf], zt[pt], lt["place"][pt]),
                     cue=content_acc(zf[cf], lf["cue_id"][cf], zt[ct], lt["cue_id"][ct]))
            res[f"L{L}_{part}"] = {k: round(v, 3) for k, v in r.items()}
            print(f"{L:>3} {part:>6} {r['xy_r2']:6.3f} {r['rho']:6.3f} {r['J']:6.2f} {r['PR']:6.1f} | "
                  f"{r['eat']:5.2f} {r['ring']:5.2f} {r['place']:5.2f} {r['cue']:5.2f}")
    figures(a, test, labt)
    js = [jaggedness(labt["xy"][e[1][1]]) for e in test]
    print(f"real xy path J (level 1): {np.nanmean(js):.2f}")
    res["xy_path_J_L1"] = round(float(np.nanmean(js)), 3)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"map_checks_{a.tag}.json").write_text(json.dumps(dict(ckpt=str(a.ckpt), results=res), indent=1))
    print("wrote", out / f"map_checks_{a.tag}.json")


if __name__ == "__main__":
    main()
