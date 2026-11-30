"""Decode the rendered kitchen JPEG shards into one uint8 array for world-model training.

Keeps every k-th env step of each episode (paper: one model frame = 5 env steps). The action of a model step is the
concatenation of the k env actions between the two kept frames (k*9 dims). Output (data/kitchen/train<size>_k<k>/):
  frames.npy  (N, size, size, 3) uint8, memory-mapped
  meta.npz    ep (N,), t (N,) env step, obs (N, 59), act (N, k*9) action FROM this frame to the next kept frame
              (zeros on the last kept frame of an episode), src dataset tag per frame

  python experiments/kitchen/build_frames.py --size 224 --k 5
"""
import argparse
import io
import pathlib

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=str(ROOT / 'data' / 'kitchen' / 'frames256'))
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--datasets', nargs='+', default=['mixed-v2', 'complete-v2'])
    a = ap.parse_args()
    out = ROOT / 'data' / 'kitchen' / f'train{a.size}_k{a.k}'
    out.mkdir(parents=True, exist_ok=True)

    shards = [f for d in a.datasets for f in sorted(pathlib.Path(a.src).glob(f'{d}_w*.npz'))]
    if not shards:
        raise SystemExit(f'no shards in {a.src}; run render_dataset.py first')
    plan, n = [], 0                                   # pass 1: choose frames, count them
    for si, f in enumerate(shards):
        d = np.load(f, allow_pickle=True)
        ep, t = d['ep'], d['t']
        keep = np.where(t % a.k == 0)[0]
        plan.append((f, keep))
        n += len(keep)
    print(f'{len(shards)} shards -> {n} frames at {a.size}px, k={a.k}', flush=True)

    frames = np.lib.format.open_memmap(out / 'frames.npy', mode='w+', dtype=np.uint8, shape=(n, a.size, a.size, 3))
    EP, T, OBS, ACT, SRC = [], [], [], [], []
    i, ep_offset = 0, 0
    for f, keep in plan:
        d = np.load(f, allow_pickle=True)
        ep, t, obs, act, jpg = d['ep'], d['t'], d['obs'], d['act'], d['jpg']
        for j in keep:
            frames[i] = np.asarray(Image.open(io.BytesIO(jpg[j])).convert('RGB').resize((a.size, a.size), Image.BILINEAR))
            # actions t .. t+k-1 of the same episode; pad with zeros past the episode end
            chunk = []
            for q in range(j, j + a.k):
                chunk.append(act[q] if q < len(ep) and ep[q] == ep[j] else np.zeros(act.shape[1], np.float32))
            ACT.append(np.concatenate(chunk))
            i += 1
        EP.append(ep[keep] + ep_offset); T.append(t[keep]); OBS.append(obs[keep])
        SRC += [f.stem.split('_w')[0]] * len(keep)
        ep_offset += 100_000                          # episode ids are per shard; make them globally unique
        print(f'{f.name}: {i}/{n}', flush=True)
    frames.flush()
    EP, T = np.concatenate(EP), np.concatenate(T)
    ACT = np.stack(ACT).astype(np.float32)
    last = np.r_[EP[1:] != EP[:-1], True]           # last kept frame of each episode has no next frame
    ACT[last] = 0
    np.savez(out / 'meta.npz', ep=EP, t=T, obs=np.concatenate(OBS).astype(np.float32), act=ACT, src=np.array(SRC))
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
