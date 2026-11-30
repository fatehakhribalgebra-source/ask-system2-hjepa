"""Run the frozen lower k blocks of V-JEPA 2.1 ViT-L once over the world-model frames and cache the tokens.

  python experiments/kitchen/cache_vjepa_lower.py --k 16
Writes data/kitchen/train224_k5/vjepa21L_lower<k>.npy, (N, 196, 1024) float16, memory-mapped, same row order as
frames.npy (224 px frames, 14 x 14 patches).
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from system2.vjepa_encoder import load_encoder  # noqa: E402
from system2.vjepa_upper import lower  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'data' / 'kitchen' / 'train224_k5'))
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--batch', type=int, default=128)
    a = ap.parse_args()
    data = pathlib.Path(a.data)
    frames = np.load(data / 'frames.npy', mmap_mode='r')
    enc = load_encoder()
    probe = lower(enc, torch.from_numpy(np.ascontiguousarray(frames[:2])), a.k)
    out = np.lib.format.open_memmap(data / f'vjepa21L_lower{a.k}.npy', mode='w+', dtype=np.float16,
                                    shape=(len(frames), *probe.shape[1:]))
    print(f'{len(frames)} frames -> {out.shape}, {out.nbytes / 2**30:.1f} GB', flush=True)
    t0 = time.time()
    for s in range(0, len(frames), a.batch):
        out[s:s + a.batch] = lower(enc, torch.from_numpy(np.ascontiguousarray(frames[s:s + a.batch])), a.k).half().cpu().numpy()
        if (s // a.batch) % 50 == 0:
            print(f'{s + a.batch}/{len(frames)} {(s + a.batch) / (time.time() - t0):.0f} frames/s', flush=True)
    out.flush()
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
