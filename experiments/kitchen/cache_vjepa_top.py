"""Cache the FULL frozen V-JEPA 2.1 output, pooled on a g x g grid, for the paper's "two-stage" baseline.

Content-Geometry paper, Sec. D / Table 6: a frozen stop-gradient encoder (V-JEPA is one) with a fresh
Linear-GELU-Linear head, predictor and action encoder trained on its output with SVReg (head SVReg weight 1 on Cube).
On Cube that gave J 1.16 and cost-to-goal rho 0.86 (Table 9). Here the trunk is frozen, so its output is computed once.

  python experiments/kitchen/cache_vjepa_top.py --k 16 --grid 2
Reads  data/kitchen/train224_k5/vjepa21L_lower<k>.npy (from cache_vjepa_lower.py)
Writes data/kitchen/train224_k5/vjepa21L_top_g<grid>.npy, (N, 1024 * g * g) float16, same row order as frames.npy.
Uses the same blocks[k:] + final norm + grid pooling as UpperEncoder, so features match the LoRA runs at step 0.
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
from system2.vjepa_upper import UpperEncoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'data' / 'kitchen' / 'train224_k5'))
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--grid', type=int, default=2)
    ap.add_argument('--batch', type=int, default=256)
    a = ap.parse_args()
    data = pathlib.Path(a.data)
    low = np.load(data / f'vjepa21L_lower{a.k}.npy', mmap_mode='r')
    full = load_encoder()
    up = UpperEncoder(full, a.k, lora_rank=-1, grid=a.grid, grad_ckpt=False).cuda().eval()
    del full
    torch.cuda.empty_cache()
    out = np.lib.format.open_memmap(data / f'vjepa21L_top_g{a.grid}.npy', mode='w+', dtype=np.float16,
                                    shape=(len(low), 1024 * a.grid * a.grid))
    print(f'{len(low)} frames -> {out.shape}, {out.nbytes / 2**20:.0f} MB', flush=True)
    t0 = time.time()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for s in range(0, len(low), a.batch):
            x = torch.from_numpy(np.ascontiguousarray(low[s:s + a.batch])).cuda()
            out[s:s + a.batch] = up.features(x).float().cpu().numpy().astype(np.float16)
            if (s // a.batch) % 20 == 0:
                print(f'{s + a.batch}/{len(low)} {(s + a.batch) / (time.time() - t0):.0f} frames/s', flush=True)
    out.flush()
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
