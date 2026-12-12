# Copied from tools/pred_split_tmaze.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Prediction error of z_sv and z_sig separately, and their cross-covariance / correlation, per level (CPU).

Clips as in training (dataset levels from the run's config, the model's own random crops), teacher-forced one-step
prediction jepa.predict(emb[:, :h], act[:, :h]) vs emb[:, 1:h+1] (the training loss), split by slice:
  mse      mean squared error on that slice (what the loss sees: the full-z loss = 32/384 mse_sv + 352/384 mse_sig)
  rel      mse / variance of the target slice (1 = no better than predicting the mean)
  copy     mse of "nothing changes" (z_t as the prediction of z_t+1), relative the same way
Cross terms over all frames: ||Cov(z_sv, z_sig)||_F^2 (the logged Cov term), RMS of the cross-correlation matrix.
  .venv-hjepa\\Scripts\\python.exe tools\\pred_split_tmaze.py --ckpt <...object.ckpt> [--clips 64]
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "H-JEPA" / "h_jepa"))
sys.path.insert(0, str(REPO / "H-JEPA"))
import stable_worldmodel as swm  # noqa: E402
from data import ZNorm  # noqa: E402

IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="tmaze_cue_food_64_val")
    ap.add_argument("--clips", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--sv-dim", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    home = os.environ.get("HJEPA_HOME", str(Path.home() / "hjepa_home"))
    model = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = getattr(model, "model", model).float().eval()
    norm = torch.load(Path(a.ckpt).parent / "normalizer.pt", map_location="cpu", weights_only=False)["stats"]
    zn = {k: ZNorm(torch.from_numpy(np.asarray(norm[k]["mean"])).float(),
                   torch.from_numpy(np.asarray(norm[k]["std"])).float()) for k in ("action", "proprio")}
    up = dict(frameskip=2, num_steps=4, window_size=1)               # tmaze_split_l3: history 3 + rollout 1
    ds = swm.data.HDF5Dataset(name=a.data, cache_dir=home,
                              keys_to_load=["pixels", "action", "xy", "qpos", "qvel", "proprio"],
                              keys_to_cache=["action", "xy", "qpos", "qvel"],
                              keys_to_merge={"proprio": [{"key": "qpos", "start": 2}, "qvel"]},
                              level1=dict(frameskip=5, num_steps=4, window_size=1), level2=up, level3=up)
    rng = np.random.default_rng(0)
    sv = a.sv_dim
    acc = {L: dict(err=[], cp=[], tgt=[], z=[]) for L in (1, 2, 3)}
    with torch.no_grad():
        for _ in range(a.repeats):
            idx = rng.choice(len(ds), a.clips, replace=False)
            items = [ds[int(i)] for i in idx]
            n = items[0]["action_level1"].shape[0]
            batch = {"pixels_level1": torch.stack([s["pixels_level1"] for s in items]).float().div(255.0)
                     .sub(IM_MEAN).div(IM_STD),
                     "proprio_level1": torch.stack([zn["proprio"](s["proprio_level1"]) for s in items]),
                     "action_level1": torch.stack([zn["action"](s["action_level1"].reshape(n, 5, -1)).reshape(n, -1)
                                                   for s in items])}
            out = model.encode_hierarchical(batch)
            for L in (1, 2, 3):
                jepa = model.get_level(L)
                emb, act = out[f"embed_{L}"], out[f"action_{L}"]
                h = 3
                pred = jepa.predict(emb[:, :h], act[:, :h])
                tgt = emb[:, 1:h + 1]
                acc[L]["err"].append((pred - tgt).reshape(-1, emb.size(-1)).numpy())
                acc[L]["cp"].append((emb[:, :h] - tgt).reshape(-1, emb.size(-1)).numpy())
                acc[L]["tgt"].append(tgt.reshape(-1, emb.size(-1)).numpy())
                acc[L]["z"].append(emb.reshape(-1, emb.size(-1)).numpy())
    res = {}
    print(f"{'lvl':>3} {'part':>5} {'mse':>8} {'rel':>6} {'copy rel':>8} {'target var':>10}")
    for L in (1, 2, 3):
        e, c, t, z = (np.concatenate(acc[L][k]) for k in ("err", "cp", "tgt", "z"))
        for part, sl in (("z_sv", slice(0, sv)), ("z_sig", slice(sv, None))):
            mse = float((e[:, sl] ** 2).mean())
            var = float(t[:, sl].var(0).mean())
            cp = float((c[:, sl] ** 2).mean())
            res[f"L{L}_{part}"] = dict(mse=round(mse, 5), rel=round(mse / var, 4), copy_rel=round(cp / var, 4),
                                       target_var=round(var, 5))
            print(f"{L:>3} {part:>5} {mse:8.4f} {mse / var:6.3f} {cp / var:8.3f} {var:10.4f}")
        zs, zg = z[:, :sv] - z[:, :sv].mean(0), z[:, sv:] - z[:, sv:].mean(0)
        C = zs.T @ zg / (len(z) - 1)
        R = C / (zs.std(0)[:, None] * zg.std(0)[None] + 1e-8)
        res[f"L{L}_cross"] = dict(cov_fro2=round(float((C ** 2).sum()), 3), corr_rms=round(float(np.sqrt((R ** 2).mean())), 4),
                                  corr_max=round(float(np.abs(R).max()), 3))
        print(f"{L:>3} cross: ||Cov(z_sv,z_sig)||^2 {res[f'L{L}_cross']['cov_fro2']:.2f}, "
              f"corr RMS {res[f'L{L}_cross']['corr_rms']:.3f}, max |corr| {res[f'L{L}_cross']['corr_max']:.2f}")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(ckpt=str(a.ckpt), clips=a.clips * a.repeats, results=res), indent=1))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
