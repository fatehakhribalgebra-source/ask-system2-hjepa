"""DINO-WM's Push-T data (pusht_noise), cached as raw frames, one every 5 env steps. 16 Dec 2026.

Source: gaoyuezhou/dino_wm on Hugging Face, byte-identical to the OSF release (sha256 442f5dee...). Nothing is added to it.
One model step = 5 env steps (DINO-WM's frameskip), so frames 0, 5, 10, ... of each episode are kept (the paper's 470k frames)
and the action of one model step is the 5 relative actions after it (10 numbers, normalised with DINO-WM's statistics).

python experiments/pusht/data.py            # data/pusht_noise/{train,val} -> data/pusht_s5/{train,val}.u8 + .npz
"""
import argparse
import pickle
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC, DST = ROOT.parent / "data" / "pusht_noise", ROOT / "data" / "pusht_s5"
SKIP, IMG = 5, 224
FRAME = IMG * IMG * 3
ACTION_MEAN = np.array([-0.0087, 0.0068], np.float32)         # datasets/pusht_dset.py of DINO-WM
ACTION_STD = np.array([0.2019, 0.2002], np.float32)


def decode(job):
    """one episode: every 5th frame, written to its own place in the big file."""
    import cv2
    import decord
    mp4, out, first, n = job
    v = decord.VideoReader(str(mp4), num_threads=1)
    assert len(v) >= (n - 1) * SKIP + 1, (mp4, len(v), n)
    x = v.get_batch(list(range(0, n * SKIP, SKIP))).asnumpy()
    if x.shape[1:3] != (IMG, IMG):
        x = np.stack([cv2.resize(f, (IMG, IMG), interpolation=cv2.INTER_AREA) for f in x])
    with open(out, "r+b") as f:
        f.seek(first * FRAME)
        f.write(x.astype(np.uint8).tobytes())
    return n


def prepare(split, workers):
    d = SRC / split
    st = torch.load(d / "states.pth", weights_only=True).float().numpy()
    vel = torch.load(d / "velocities.pth", weights_only=True).float().numpy()
    act = torch.load(d / "rel_actions.pth", weights_only=True).float().numpy() / 100.0
    with open(d / "seq_lengths.pkl", "rb") as f:
        ln = np.asarray(pickle.load(f)).astype(int)
    act = (act - ACTION_MEAN) / ACTION_STD
    n = (ln - 1) // SKIP + 1                                   # states kept: 0, 5, ... <= ln - 1
    off = np.r_[0, np.cumsum(n)]
    S, A = np.zeros((off[-1], 7), np.float32), np.zeros((off[-1], SKIP * 2), np.float32)
    for e in range(len(ln)):
        t = np.arange(n[e]) * SKIP
        S[off[e]:off[e + 1]] = np.c_[st[e, t], vel[e, t]]
        a = np.zeros((n[e] * SKIP, 2), np.float32)
        k = min(ln[e], n[e] * SKIP)
        a[:k] = act[e, :k]
        A[off[e]:off[e + 1]] = a.reshape(n[e], -1)              # the last one can be padded; windows never use it
    DST.mkdir(parents=True, exist_ok=True)
    out = DST / f"{split}.u8"
    with open(out, "wb") as f:
        f.truncate(int(off[-1]) * FRAME)
    jobs = [(d / "obses" / f"episode_{e:03d}.mp4", out, int(off[e]), int(n[e])) for e in range(len(ln))]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(decode, jobs, chunksize=16), 1):
            if k % 1000 == 0 or k == len(jobs):
                print(f"{split}: {k}/{len(jobs)} episodes, {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez(DST / f"{split}.npz", state=S, action=A, off=off, ep_len=ln)     # written last = complete
    print(f"{split}: {len(ln)} episodes, {off[-1]} states, {off[-1] * FRAME / 2 ** 30:.0f} GB", flush=True)


class Split:
    """state: (N, 7) agent xy, block xy, block angle, agent velocity. action[i]: the 5 env actions after state i."""

    def __init__(self, split):
        z = np.load(DST / f"{split}.npz")
        self.state, self.action, self.off, self.ep_len = z["state"], z["action"], z["off"], z["ep_len"]
        self.path, self.n = DST / f"{split}.u8", len(self.state)

    def starts(self, h):
        """first index of every window of h states inside one episode."""
        return np.concatenate([np.arange(a, b - h + 1) for a, b in zip(self.off[:-1], self.off[1:]) if b - a >= h])

    def frames(self, i, k=1, f=None):
        """k consecutive states from i: uint8 (k, 224, 224, 3)."""
        if f is None:
            with open(self.path, "rb") as g:
                return self.frames(i, k, g)
        f.seek(int(i) * FRAME)
        return np.frombuffer(f.read(k * FRAME), np.uint8).reshape(k, IMG, IMG, 3)

    def pick(self, idx):
        with open(self.path, "rb") as f:
            return np.stack([self.frames(i, 1, f)[0] for i in idx])


class Windows:
    """endless random windows, read from disk by threads: uint8 frames (B, h, 224, 224, 3) and actions (B, h - 1, 10)."""

    def __init__(self, split, h, batch, seed=0, threads=6, depth=12):
        self.s, self.h, self.batch, self.starts = split, h, batch, split.starts(h)
        self.q = queue.Queue(depth)
        for k in range(threads):
            threading.Thread(target=self._work, args=(np.random.default_rng([seed, k]),), daemon=True).start()

    def _work(self, rng):
        try:
            with open(self.s.path, "rb", buffering=0) as f:
                while True:
                    i = self.starts[rng.integers(0, len(self.starts), self.batch)]
                    x = np.stack([self.s.frames(j, self.h, f) for j in i])
                    a = np.stack([self.s.action[j:j + self.h - 1] for j in i])
                    self.q.put((torch.from_numpy(x).pin_memory(), torch.from_numpy(a).pin_memory()))
        except Exception as e:                                  # a dead reader must stop the run, not hang it
            self.q.put(e)

    def next(self):
        b = self.q.get()
        if isinstance(b, Exception):
            raise b
        return b[0].cuda(non_blocking=True), b[1].cuda(non_blocking=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    for s in ("val", "train"):
        prepare(s, a.workers)
