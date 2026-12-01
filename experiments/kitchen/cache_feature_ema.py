"""Causal EMA of the frozen V-JEPA pooled features within each episode: f~_t = a f_t + (1-a) f~_{t-1}.

  python experiments/kitchen/cache_feature_ema.py [--grid 2] [--a 0.5]
Why: on the raw features J is 5.5 and an EMA with a = 0.5 alone gives J 3.4 at no content loss
(results/kitchen/reference_frozen_g2.json) -- frame-to-frame jitter, which a video encoder would integrate away.
Only past frames are used, so it is a legal state estimate for the world model. Writes vjepa21L_top_g{grid}_ema{a}.npy.
"""
import argparse
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', type=int, default=2)
    ap.add_argument('--a', type=float, default=0.5)
    a = ap.parse_args()
    data = ROOT / 'data' / 'kitchen' / 'train224_k5'
    ep = np.load(data / 'meta.npz')['ep']
    f = np.load(data / f'vjepa21L_top_g{a.grid}.npy', mmap_mode='r')
    out = np.lib.format.open_memmap(data / f'vjepa21L_top_g{a.grid}_ema{str(a.a).replace(".", "")}.npy', 'w+',
                                    dtype=f.dtype, shape=f.shape)
    prev = None
    for i in range(len(f)):
        x = np.asarray(f[i], dtype=np.float32)
        prev = x if i == 0 or ep[i] != ep[i - 1] else a.a * x + (1 - a.a) * prev
        out[i] = prev
    out.flush()
    print('done', out.shape)


if __name__ == '__main__':
    main()
