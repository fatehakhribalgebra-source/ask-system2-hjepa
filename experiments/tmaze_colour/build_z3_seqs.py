# Copied from experiments/tmaze_colour/build_z3_seqs.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Level-3 latent sequences of real AntMaze episodes WITH their level-3 actions, for the fast L3 head (11 Dec).

Encoded exactly as experiments/antmaze/build/build_latent_seqs.py (frozen released ant_hjepa_l3, encode_hierarchical,
no crops): level 3 = one latent every 20 env steps. The action of level-3 step t = the 20 normalised env actions
between z3[t] and z3[t+1], concatenated (as train_levels.py uses the 5 env actions of one PointMaze model step).
xy is for the map checks only.

  python experiments/tmaze_colour/build_z3_seqs.py --episodes 1250
  -> data/tmaze_colour/z3_seqs.npz  (z (N, T, D) fp16, act (N, T-1, 160), xy (N, T, 2), ep (N,))
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'H-JEPA' / 'h_jepa'))
os.environ.setdefault('HJEPA_HOME', str(ROOT / 'data'))

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
FS, L3 = 5, 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'data' / 'datasets' / 'visual_antmaze_medium_stitch_val.h5'))
    ap.add_argument('--ckpt', default=str(ROOT / 'data' / 'ckpts' / 'ant' / 'ant_hjepa_l3' / 'seed42' / 'ant_hjepa_l3_object.ckpt'))
    ap.add_argument('--episodes', type=int, default=1250)
    ap.add_argument('--out', default=str(ROOT / 'data' / 'tmaze_colour' / 'z3_seqs.npz'))
    a = ap.parse_args()
    dev = 'cuda'
    model = torch.load(a.ckpt, map_location='cpu', weights_only=False).to(dev).eval()
    model.interpolate_pos_encoding = True
    for j in model.jepas:
        j.target_length = None
    norm = torch.load(pathlib.Path(a.ckpt).parent / 'normalizer.pt', weights_only=False)['stats']
    am, asd = (np.asarray(norm['action'][k], np.float32).reshape(-1) for k in ('mean', 'std'))
    pm, psd = (np.asarray(norm['proprio'][k], np.float32).reshape(-1) for k in ('mean', 'std'))
    f = h5py.File(a.data, 'r')
    offs, lens = f['ep_offset'][:], f['ep_len'][:]
    Z, ACT, XY, EP = [], [], [], []
    T = None
    for e in range(min(a.episodes, len(offs))):
        o, n = int(offs[e]), int(lens[e])
        idx = np.arange(0, n - FS + 1, FS)
        if len(idx) < 8:
            continue
        px = torch.from_numpy(f['pixels'][o + idx[0]: o + idx[-1] + 1: FS]).float().div(255)
        px = ((px.permute(0, 3, 1, 2)[None] - IMAGENET_MEAN) / IMAGENET_STD).to(dev)
        qpos, qvel = f['qpos'][o: o + n], f['qvel'][o: o + n]
        prop = (np.concatenate([qpos[idx, 2:], qvel[idx]], 1).astype(np.float32) - pm) / psd
        act_env = (f['action'][o: o + n].astype(np.float32) - am) / asd
        act = np.stack([act_env[i: i + FS].reshape(-1) for i in idx])
        info = {'pixels_level1': px, 'proprio_level1': torch.from_numpy(prop)[None].to(dev),
                'action_level1': torch.from_numpy(act)[None].to(dev)}
        with torch.no_grad():
            z = model.encode_hierarchical(info, sparse_level1_encode=False)['embed_3'][0].float().cpu().numpy()
        z = z.reshape(len(z), -1)
        t = np.arange(len(z)) * L3
        keep = int(np.sum(t + L3 <= n))                      # steps whose 20 actions all exist
        if keep < 4:
            continue
        T = keep if T is None else min(T, keep)
        a3 = np.stack([act_env[s: s + L3].reshape(-1) for s in t[:keep - 1]])
        Z.append(z[:keep]); ACT.append(a3); XY.append(f['xy'][o: o + n][t[:keep]].astype(np.float32)); EP.append(e)
        if e % 100 == 0:
            print(f'episode {e}: z3 {z.shape} keep {keep}', flush=True)
    Z = np.stack([z[:T] for z in Z]).astype(np.float16)
    ACT = np.stack([x[:T - 1] for x in ACT]).astype(np.float32)
    XY = np.stack([x[:T] for x in XY])
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, z=Z, act=ACT, xy=XY, ep=np.array(EP))
    print('saved', a.out, dict(z=Z.shape, act=ACT.shape, xy=XY.shape), flush=True)


if __name__ == '__main__':
    main()
