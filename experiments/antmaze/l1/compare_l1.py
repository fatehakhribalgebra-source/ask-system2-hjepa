# Copied from experiments/antmaze/l1/compare_l1.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Level-1 maps on the same frames: H-JEPA's released level 1 (baseline) vs our ~40 M level 1 (8 Dec 2026).

Frames every 5 env steps (one model step) of whole episodes: readout fitted on 100 train episodes, tested on 200 val
episodes (never trained on). Checks (ask/worldmodel/slow_svreg.py): xy ridge R2 and median error, cost-to-goal rho (Spearman of
latent L2 vs true xy distance), jaggedness J (1 = smooth), participation ratio PR.

python experiments/antmaze/l1/compare_l1.py --ours data/ant_l1/runs/l1_svreg_30m/ckpt.pt
-> results/antmaze/l1/compare_<name>.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HJEPA_HOME", str(ROOT / "data"))
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

from experiments.antmaze.l1.train_ant_l1 import SKIP, TRAIN_H5, VAL_H5, build_model, stats, to_visual
from ask.worldmodel.slow_svreg import cost_to_goal_rho, jaggedness, participation_ratio, ridge_r2

HJ_CKPT = ROOT / "data" / "ckpts" / "ant" / "ant_hjepa_l3" / "seed42" / "ant_hjepa_l3_object.ckpt"
IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def episodes(path, n, seed):
    """Yield (pixels (T,64,64,3), proprio29 (T,29), qpos/qvel proprio27 (T,27), actions (T, 40) raw, xy (T,2))."""
    with h5py.File(path, "r") as h:
        off, ln = h["ep_offset"][:], h["ep_len"][:]
        for e in np.sort(np.random.default_rng(seed).choice(len(off), n, replace=False)):
            o, L = int(off[e]), int(ln[e])
            idx = np.arange(0, L - SKIP + 1, SKIP)
            a = h["action"][o:o + L]
            act = np.stack([a[i:i + SKIP].reshape(-1) for i in idx])
            qp, qv = h["qpos"][o:o + L], h["qvel"][o:o + L]
            yield (h["pixels"][o:o + L][idx], h["proprio"][o:o + L][idx], np.concatenate([qp[idx, 2:], qv[idx]], 1),
                   np.nan_to_num(act), h["xy"][o:o + L][idx])


@torch.no_grad()
def enc_hjepa(dv):
    m = torch.load(HJ_CKPT, map_location="cpu", weights_only=False).to(dv).eval()
    m.interpolate_pos_encoding = True
    for j in m.jepas:
        j.target_length = None
    nm = torch.load(HJ_CKPT.parent / "normalizer.pt", weights_only=False)["stats"]
    am, asd, pm, psd = (np.asarray(nm[g][k], np.float32).reshape(-1) for g in ("action", "proprio") for k in ("mean", "std"))

    @torch.no_grad()
    def f(px, pr29, pr27, act):
        x = torch.from_numpy(px).float().div(255).permute(0, 3, 1, 2)[None]
        x = ((x - IM_MEAN) / IM_STD).to(dv)
        a = ((act.reshape(len(act), SKIP, 8).astype(np.float32) - am) / asd).reshape(len(act), -1)   # per env step stats
        info = {"pixels_level1": x, "proprio_level1": torch.from_numpy((pr27.astype(np.float32) - pm) / psd)[None].to(dv),
                "action_level1": torch.from_numpy(a)[None].to(dv)}
        return m.encode_hierarchical(info, sparse_level1_encode=False)["embed_1"][0].flatten(1).float().cpu().numpy()
    return f


@torch.no_grad()
def enc_ours(ckpt, dv_unused, init=None):
    wm, parts, dv = build_model(init)
    if ckpt:
        full = torch.load(ckpt, map_location="cpu", weights_only=False)
        import experiments.antmaze.l1.train_ant_l1 as T
        T.IMG = full.get("args", {}).get("img_size", 224)          # score at the size the run trained with
        print(f"image size {T.IMG}", flush=True)
        sd = full["model"]
        for k, mod in parts.items():
            mod.load_state_dict({n: x.float() for n, x in sd[k].items()})
    wm.eval(); st = stats()

    @torch.no_grad()
    def f(px, pr29, pr27, act):
        out = []
        for i in range(0, len(px), 64):
            vis = to_visual(torch.from_numpy(px[i:i + 64])[:, None], dv)
            pr = torch.from_numpy(((pr29[i:i + 64] - st["pm"]) / st["ps"]).astype(np.float32))[:, None].to(dv)
            with torch.autocast("cuda", torch.bfloat16):
                z = wm.encode_obs(dict(visual=vis, proprio=pr))["visual"]
            out.append(z.flatten(1).float().cpu().numpy())
        return np.concatenate(out)
    return f


def checks(f):
    Z, Y, Zs = {}, {}, []
    for split, path, n, seed in (("fit", TRAIN_H5, 100, 1), ("test", VAL_H5, 200, 2)):
        zs, ys = [], []
        for px, p29, p27, act, xy in episodes(path, n, seed):
            z = f(px, p29, p27, act); zs.append(z); ys.append(xy)
            if split == "test":
                Zs.append(z)
        Z[split], Y[split] = np.concatenate(zs), np.concatenate(ys).astype(np.float64)
    r2 = ridge_r2(Z["fit"], Y["fit"], Z["test"], Y["test"])
    # median xy error with the same ridge (alpha chosen inside ridge_r2 is not returned: refit at alpha 1 on z-scored)
    mu, sd = Z["fit"].mean(0), Z["fit"].std(0) + 1e-6
    A = (Z["fit"] - mu) / sd; ym = Y["fit"].mean(0)
    w = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ (Y["fit"] - ym))
    err = np.linalg.norm(((Z["test"] - mu) / sd) @ w + ym - Y["test"], axis=1)
    return dict(dim=int(Z["test"].shape[1]), xy_r2=round(float(r2.mean()), 3), xy_p50=round(float(np.median(err)), 3),
                rho=round(cost_to_goal_rho(Z["test"], Y["test"]), 3),
                J=round(float(np.nanmean([jaggedness(z) for z in Zs])), 3), PR=round(participation_ratio(Z["test"]), 1))


def main():
    """One model per process: H-JEPA and temporal-straightening both have a top-level 'models' package."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["hjepa", "warm", "ours"])
    ap.add_argument("--ours", default="", help="our level-1 training checkpoint (ckpt.pt), for --which ours")
    a = ap.parse_args()
    dv = torch.device("cuda")
    if a.which == "hjepa":
        sys.path.insert(0, str(ROOT / "H-JEPA" / "h_jepa"))
        r, name = checks(enc_hjepa(dv)), "hjepa_l1_released"
    elif a.which == "warm":
        r, name = checks(enc_ours("", dv, init="checkpoints/ts_many/long_f05.pt")), "long_f05_warm_start"
    else:
        r, name = checks(enc_ours(a.ours, dv)), Path(a.ours).parent.name
    out = ROOT / "results" / "antmaze" / "l1" / f"compare_{name}.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(which=a.which, ckpt=a.ours, checks=r), indent=1))
    print("RESULT", name, json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
