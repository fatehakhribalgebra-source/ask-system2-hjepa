"""Map checks on the frozen V-JEPA 2.1 pooled features themselves (no training) -- the fair bar for runs on the same cache.

  python experiments/kitchen/reference_frozen_features.py [--grid 2]
Same held-out split and checks as train_slow_svreg.py. Rows: raw pooled features; PCA to 384 / 128 (fit on train
episodes); a causal EMA over each episode (a = 0.5) of the raw features, to see how much of J is frame-to-frame jitter.
Writes results/kitchen/reference_frozen_g{grid}.json.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'kitchen'))
from train_slow_svreg import map_checks  # noqa: E402


class Fixed(torch.nn.Module):
    def __init__(self, fn):
        super().__init__(); self.fn = fn

    def encode(self, x):
        return self.fn(x.float())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    data = ROOT / 'data' / 'kitchen' / 'train224_k5'
    meta = dict(np.load(data / 'meta.npz'))
    feats = np.load(data / f'vjepa21L_top_g{a.grid}.npy', mmap_mode='r')
    ep = meta['ep']
    eps = np.unique(ep); rng = np.random.default_rng(a.seed); rng.shuffle(eps)
    held = np.sort(eps[: int(len(eps) * 0.25)])
    tr = np.where(~np.isin(ep, held))[0]
    sub = np.sort(np.random.default_rng(0).choice(tr, 8000, replace=False))
    X = torch.from_numpy(np.asarray(feats[sub], dtype=np.float32)).cuda()
    mu = X.mean(0)
    _, _, V = torch.linalg.svd(X - mu, full_matrices=False)
    out = {}
    out['raw'] = map_checks(Fixed(lambda x: x), feats, meta, held, 'cuda')
    for k in (384, 128):
        P = V[:k].T.contiguous()
        out[f'pca{k}'] = map_checks(Fixed(lambda x, P=P: (x - mu) @ P), feats, meta, held, 'cuda')
    # causal EMA within episodes: precompute smoothed features for all frames
    f = np.asarray(feats, dtype=np.float32)
    sm = np.empty_like(f)
    for i in range(len(f)):
        sm[i] = f[i] if i == 0 or ep[i] != ep[i - 1] else 0.5 * f[i] + 0.5 * sm[i - 1]
    out['raw_ema0.5'] = map_checks(Fixed(lambda x: x), sm, meta, held, 'cuda')
    for n, m in out.items():
        print(n, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if k != 'readout_r2'}),
              {k: round(v, 2) for k, v in m['readout_r2'].items()})
    p = ROOT / 'results' / 'kitchen' / f'reference_frozen_g{a.grid}.json'
    p.write_text(json.dumps(out, indent=1))
    print('->', p)


if __name__ == '__main__':
    main()
