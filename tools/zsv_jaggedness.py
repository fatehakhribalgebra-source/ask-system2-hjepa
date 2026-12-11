"""Jaggedness of latent trajectories (z_sv, z_sig) per level, against the true xy path, on validation episodes.

CPU only (safe while training uses the GPU). For each episode: one long clip (level-1 frames every 5 env steps),
encoded densely through all levels with no random crop. Per trajectory x_t (t = level steps):
  J     = mean ||x_{t+1} - 2 x_t + x_{t-1}|| / mean ||x_{t+1} - x_t||   (0 = straight; ~1.4 = random steps; 2 = back-and-forth)
  cos   = mean cosine between consecutive steps                          (1 = smooth; 0 = random; -1 = zig-zag)
  ratio = path length / straight-line distance over 8-step windows        (1 = straight)
Run from the repo root:
  .venv-hjepa\\Scripts\\python.exe tools\\zsv_jaggedness.py --ckpt <...object.ckpt> [--episodes 16] [--frames 40]
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "H-JEPA" / "h_jepa"))
sys.path.insert(0, str(REPO / "H-JEPA"))
import stable_worldmodel as swm  # noqa: E402
from data import ZNorm  # noqa: E402

IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def stats(x, win=8):
    """x: [T, D] numpy. Returns J, cos, ratio."""
    d1 = np.diff(x, axis=0)
    d2 = np.diff(x, n=2, axis=0)
    n1 = np.linalg.norm(d1, axis=1)
    J = float(np.linalg.norm(d2, axis=1).mean() / (n1.mean() + 1e-12))
    a, b = d1[:-1], d1[1:]
    cos = float(np.mean((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))
    ratios = []
    for s in range(0, len(x) - win, win):
        chord = np.linalg.norm(x[s + win] - x[s])
        path = n1[s:s + win].sum()
        if chord > 1e-6:
            ratios.append(path / chord)
    return J, cos, float(np.median(ratios)) if ratios else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="tmaze_cue_food_64_val")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--sv-dim", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    home = os.environ.get("HJEPA_HOME", str(Path.home() / "hjepa_home"))

    model = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = getattr(model, "model", model).float().eval()
    norm = torch.load(Path(a.ckpt).parent / "normalizer.pt", map_location="cpu", weights_only=False)["stats"]
    zn = {k: ZNorm(torch.from_numpy(np.asarray(norm[k]["mean"])).float(),
                   torch.from_numpy(np.asarray(norm[k]["std"])).float()) for k in ("action", "proprio")}

    lv = dict(frameskip=5, num_steps=a.frames, window_size=1)
    up = dict(frameskip=2, num_steps=4, window_size=1)
    ds = swm.data.HDF5Dataset(name=a.data, cache_dir=home,
                              keys_to_load=["pixels", "action", "xy", "qpos", "qvel", "proprio"],
                              keys_to_cache=["action", "xy", "qpos", "qvel"],
                              keys_to_merge={"proprio": [{"key": "qpos", "start": 2}, "qvel"]},
                              level1=lv, level2=up, level3=up)
    first = {}
    for i, (ep, start) in enumerate(ds.clip_indices):
        first.setdefault(ep, i)
    eps = sorted(first)[: a.episodes]
    print(f"{len(first)} episodes long enough ({a.frames} frames = {a.frames * 5} env steps); using {len(eps)}")

    for j in model.jepas:            # dense, uncropped encoding
        j.target_length = None
    acc = {}
    with torch.no_grad():
        for ep in eps:
            s = ds[first[ep]]
            px = s["pixels_level1"][None].float().div(255.0).sub(IM_MEAN).div(IM_STD)
            batch = {"pixels_level1": px,
                     "proprio_level1": zn["proprio"](s["proprio_level1"])[None],
                     "action_level1": zn["action"](s["action_level1"].reshape(a.frames, 5, -1)).reshape(1, a.frames, -1)}
            out = model.encode_hierarchical(batch, sparse_level1_encode=False)
            xy = s["xy_level1"].numpy()
            for L in (1, 2, 3):
                z = out[f"embed_{L}"][0].numpy()
                step = 2 ** (L - 1)
                xyL = xy[: len(z) * step: step][: len(z)]
                for name, traj in (("z_sv", z[:, : a.sv_dim]), ("z_sig", z[:, a.sv_dim:]), ("xy", xyL)):
                    if len(traj) < 4:
                        continue
                    acc.setdefault((L, name), []).append(stats(traj, win=max(2, 8 // step)))
    res = {}
    print(f"{'level':>5} {'traj':>6} {'J':>6} {'cos':>6} {'path/chord':>10}   (J: 0 straight, 1.4 random, 2 zig-zag)")
    for (L, name), v in sorted(acc.items()):
        m = np.nanmean(np.array(v), axis=0)
        res[f"L{L}_{name}"] = dict(J=round(float(m[0]), 3), cos=round(float(m[1]), 3), path_over_chord=round(float(m[2]), 3),
                                   n=len(v))
        print(f"{L:>5} {name:>6} {m[0]:6.2f} {m[1]:6.2f} {m[2]:10.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(ckpt=str(a.ckpt), data=a.data, episodes=len(eps), frames=a.frames,
                                               results=res), indent=1))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
