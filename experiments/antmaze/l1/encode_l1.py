# Copied from experiments/antmaze/l1/encode_l1.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Encode AntMaze episodes with our level 1 (one latent per model step = 5 env steps), for levels 2-3 (8 Dec 2026).

Writes memory-mapped fp16 arrays (never held whole in RAM; user rule 8 Dec):
  data/ant_l1/latents/<tag>/<split>_z.npy    (E, T, 384)  visual latent of frames 0, 5, 10, ... (T = 80 for 402 steps)
  data/ant_l1/latents/<tag>/<split>_xy.npy   (E, T, 2)    ant xy at those frames (analysis only)
  data/ant_l1/latents/<tag>/<split>_act.npy  (E, T, 40)   normalised env actions of each model step (5 x 8)
  data/ant_l1/latents/<tag>/<split>_meta.json
Resumable: episodes already written (meta 'done') are skipped.

python experiments/antmaze/l1/encode_l1.py --ckpt data/ant_l1/runs/<run>/ckpt.pt --split train --episodes 25000
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

import experiments.antmaze.l1.train_ant_l1 as T

SPLITS = dict(train=T.TRAIN_H5, val=T.VAL_H5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=list(SPLITS), required=True)
    ap.add_argument("--episodes", type=int, default=0, help="0 = all; else the first N of a fixed random order")
    ap.add_argument("--tag", default="", help="output folder name (default: the run folder name)")
    a = ap.parse_args()
    full = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False)
    T.IMG = full.get("args", {}).get("img_size", 224)
    wm, parts, dv = T.build_model(None)
    for k, m in parts.items():
        m.load_state_dict({n: x.float() for n, x in full["model"][k].items()})
    wm.eval(); st = T.stats()
    out = ROOT / "data" / "ant_l1" / "latents" / (a.tag or Path(a.ckpt).parent.name); out.mkdir(parents=True, exist_ok=True)
    with h5py.File(SPLITS[a.split], "r", rdcc_nbytes=16 * 2**20) as h:
        off, ln = h["ep_offset"][:], h["ep_len"][:]
        order = np.random.default_rng(0).permutation(len(off))
        eps = np.sort(order[:a.episodes] if a.episodes else order)
        Tn = int(ln.min()) // T.SKIP                               # 402 -> 80 model steps (frames 0 .. 395)
        E = len(eps)
        mode = "r+" if (out / f"{a.split}_z.npy").exists() else "w+"
        Z = np.lib.format.open_memmap(out / f"{a.split}_z.npy", mode, np.float16, (E, Tn, 384))
        XY = np.lib.format.open_memmap(out / f"{a.split}_xy.npy", mode, np.float32, (E, Tn, 2))
        AC = np.lib.format.open_memmap(out / f"{a.split}_act.npy", mode, np.float16, (E, Tn, T.SKIP * 8))
        mf = out / f"{a.split}_meta.json"
        meta = json.loads(mf.read_text()) if mf.exists() else dict(ckpt=a.ckpt, split=a.split, episodes=eps.tolist(), T=Tn, img=T.IMG, done=0)
        t0 = time.time()
        for i in range(meta["done"], E):
            o = int(off[eps[i]])
            idx = np.arange(Tn) * T.SKIP
            px = h["pixels"][o:o + Tn * T.SKIP][idx]
            pr = ((h["proprio"][o:o + Tn * T.SKIP][idx] - st["pm"]) / st["ps"]).astype(np.float32)
            ac = h["action"][o:o + Tn * T.SKIP].reshape(Tn, T.SKIP, 8)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                z = wm.encode_obs(dict(visual=T.to_visual(torch.from_numpy(px)[None], dv), proprio=torch.from_numpy(pr)[None].to(dv)))["visual"]
            Z[i] = z[0].flatten(1).float().cpu().numpy().astype(np.float16)
            XY[i] = h["xy"][o:o + Tn * T.SKIP][idx]
            AC[i] = np.nan_to_num((ac - st["am"]) / st["as_"]).reshape(Tn, -1).astype(np.float16)
            if (i + 1) % 250 == 0 or i + 1 == E:
                Z.flush(); XY.flush(); AC.flush(); meta["done"] = i + 1; mf.write_text(json.dumps(meta))
                r = (i + 1 - 0) / max(time.time() - t0, 1e-6)
                print(f"  {a.split} {i + 1}/{E} episodes, {r:.1f} ep/s", flush=True)
    print("RESULT", out, flush=True)


if __name__ == "__main__":
    main()
