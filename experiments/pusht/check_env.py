"""Does the env on this PC reproduce DINO-WM's recorded data? Replays held-out actions and compares states and pictures."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from experiments.pusht.data import SRC, Split
from experiments.pusht.plan import make_env
from experiments.pusht.train_geometry import state_distance

va, env, d = Split("val"), make_env(), SRC / "val"
st = np.concatenate([torch.load(d / f, weights_only=True).float().numpy() for f in ("states.pth", "velocities.pth")], -1)
act = torch.load(d / "rel_actions.pth", weights_only=True).float().numpy() / 100
err, pix = [], []
for e in range(len(va.ep_len)):
    obs, s = env.rollout(0, st[e, 0], act[e, :25])
    err.append(state_distance(s[-1:], st[e, 25:26])[0])
    pix += [np.abs(obs["visual"][5 * k].astype(float) - va.frames(va.off[e] + k)[0]).mean() for k in (0, 5)]
print(f"after 25 replayed steps: state error median {np.median(err):.2f} px, max {np.max(err):.2f} px "
      f"(success tolerance 20); picture difference mean {np.mean(pix):.2f} / 255, max {np.max(pix):.2f}")
