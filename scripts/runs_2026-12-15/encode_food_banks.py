"""DINOv2 for the food sense only (15 Dec 2026, CPU): same output as experiments/mouse/encode_dino.py, but only the frames that
food_game.Eyes reads with --flag are encoded (eating with eat_phase >= 0.2, and every second walking frame); the other rows stay 0.
The eating and walking banks are then the same as from a full encode.
python scripts/runs_2026-12-15/cpu_run.py scripts/runs_2026-12-15/encode_food_banks.py data/pointmaze_ego/<name>"""
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, ".")
from experiments.mouse.encode_dino import features, load_dino

d = Path(sys.argv[1])
shards = sorted(d.glob("w*.h5"))
sizes, keep = [], []
for s in shards:
    with h5py.File(s, "r") as h:
        n = int(h.attrs.get("n_frames", len(h["eating"])))
        sizes.append(n)
        ea, ph = h["eating"][:n], h["eat_phase"][:n]
        keep.append((ea, ph))
ea = np.concatenate([k[0] for k in keep])
ph = np.concatenate([k[1] for k in keep])
eat, walk = (ea > 0) & (ph >= 0.2), np.flatnonzero(ea == 0)[::2]
want = np.zeros(len(ea), bool)
want[eat] = True
want[walk] = True
print("encoding", want.sum(), "of", len(ea), "frames (eat", eat.sum(), "walk", len(walk), ")", flush=True)
dino = load_dino("cuda")
out = np.lib.format.open_memmap(d / "dino_s14_g2.npy", "w+", np.float16, (len(ea), 1920))
off, t0, done = 0, time.time(), 0
for s, n in zip(shards, sizes):
    idx = np.flatnonzero(want[off:off + n])
    with h5py.File(s, "r") as h:
        for i in range(0, len(idx), 64):
            j = idx[i:i + 64]
            out[off + j] = features(dino, h["pixels"][j[0]:j[-1] + 1][j - j[0]], "cuda").cpu().numpy().astype(np.float16)
            done += len(j)
            if (i // 64) % 50 == 0:
                print(f"{s.name} {done}/{want.sum()}  {done / (time.time() - t0):.0f} frames/s", flush=True)
    off += n
out.flush()
json.dump(dict(shards=[s.name for s in shards], sizes=sizes, offsets=list(np.cumsum([0] + sizes[:-1]).tolist()), dim=1920,
               model="dinov2_vits14", grid=2, encoded="food banks only (eat_phase >= 0.2 eating, every 2nd walking frame)"),
          open(d / "dino_s14_g2.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s")
