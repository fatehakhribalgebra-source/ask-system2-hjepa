# Copied from experiments/pointmaze_ts/encode_split.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Encode one split of the PointMaze-medium data into the released model's 384-d visual latent, one latent per
model step (every `frameskip` = 5 env steps). Streams into memory-mapped .npy files and resumes by chunk.

python experiments/pointmaze_ts/encode_split.py --split train [--max-episodes 20]
-> data/ts_latents/medium_<split>_{z,state,ep,t}.npy  (+ _progress.txt)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from experiments.pointmaze_ts.ts_world import ROOT, World
from ask.system2.safe_runtime import StepMeter

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["train", "val"], default="train")
ap.add_argument("--max-episodes", type=int, default=0)
ap.add_argument("--chunk", type=int, default=100, help="episodes per chunk (resume unit)")
a = ap.parse_args()

W = World()
eps = W.train_idx if a.split == "train" else W.val_idx
eps = np.sort(eps)
if a.max_episodes:
    eps = eps[: a.max_episodes]
fs = W.frameskip
T = W.states_all.shape[1]
ts = np.arange(0, T, fs)                     # 0, 5, ..., 95 -> 20 latents per episode
n = len(eps) * len(ts)
out = ROOT / "data" / "ts_latents"; out.mkdir(parents=True, exist_ok=True)
tag = f"medium_{a.split}" + (f"_first{a.max_episodes}" if a.max_episodes else "")
paths = {k: out / f"{tag}_{k}.npy" for k in ("z", "state", "ep", "t")}
prog = out / f"{tag}_progress.txt"
done = int(prog.read_text()) if prog.exists() else 0
mode = "r+" if done and paths["z"].exists() else "w+"
Z = np.lib.format.open_memmap(paths["z"], mode=mode, dtype=np.float32, shape=(n, 384))
S = np.lib.format.open_memmap(paths["state"], mode=mode, dtype=np.float32, shape=(n, 4))
E = np.lib.format.open_memmap(paths["ep"], mode=mode, dtype=np.int32, shape=(n,))
TT = np.lib.format.open_memmap(paths["t"], mode=mode, dtype=np.int16, shape=(n,))
meter = StepMeter(ROOT / "logs" / "jobs" / f"encode_{tag}.meter.json")
print(f"{tag}: {len(eps)} episodes x {len(ts)} steps = {n} latents; resuming at episode {done}", flush=True)
t0 = time.time()
for c in range(done, len(eps), a.chunk):
    ce = eps[c:c + a.chunk]
    st = W.states_all[ce][:, ts].reshape(-1, 4)
    sl = slice(c * len(ts), (c + len(ce)) * len(ts))
    Z[sl] = W.encode_states(st)
    S[sl] = st
    E[sl] = np.repeat(ce, len(ts))
    TT[sl] = np.tile(ts, len(ce))
    for m in (Z, S, E, TT):
        m.flush()
    prog.write_text(str(c + len(ce)))
    meter.step()
    print(f"  episodes {c + len(ce)}/{len(eps)}  {time.time() - t0:.0f}s  {meter.write()}", flush=True)
(out / f"{tag}_meta.json").write_text(json.dumps({"model": "medium_cos1e-1_projglobal_dim384_hw1_sgTrue_lr1e-6",
    "split": a.split, "split_seed": 42, "train_fraction": 0.9, "episodes": len(eps), "steps_per_episode": len(ts),
    "frameskip": fs, "latent": "visual, global projector 1x384"}, indent=1))
print("done", flush=True)
