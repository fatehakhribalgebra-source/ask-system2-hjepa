"""A fixed random subset of whole episodes of the H-JEPA AntMaze files, without downloading the 22 GB file. 18 Dec 2026.

Reads the released HDF5 over HTTP range requests. The needed parts are fetched in parallel into a sparse local
copy of the file (same byte layout), which h5py then reads as usual, so every value is exactly the released one.
Kept: every 5th frame (one model step = 5 env steps, as in experiments/pusht/data.py) and all actions, qpos, qvel, xy.

python fetch_subset.py --split train --episodes 4000 --out DIR
-> DIR/<split>_px.npy (E, T, 64, 64, 3) uint8, DIR/<split>.npz (episodes, action (E, T, 40), qpos, qvel, xy at the kept frames)
"""
import argparse
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import requests

FILES = dict(train="visual_antmaze_medium_explore_stitch_train.h5", val="visual_antmaze_medium_stitch_val.h5")
BASE = "https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/main/"
SKIP, BLOCK = 5, 2 ** 20


class Remote(io.RawIOBase):
    """Seekable file over HTTP ranges; everything fetched is kept in a sparse local file."""

    def __init__(self, url, local):
        self.url, self.loc, self.pos, self.lock = url, threading.local(), 0, threading.Lock()
        r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self.n = (self.size + BLOCK - 1) // BLOCK
        self.mapf = Path(str(local) + ".have.npy")
        self.have = np.load(self.mapf) if self.mapf.exists() else np.zeros(self.n, bool)
        if not Path(local).exists():
            open(local, "wb").close()
            import subprocess
            subprocess.run(["fsutil", "sparse", "setflag", str(local)], capture_output=True)
            with open(local, "r+b") as f:
                f.truncate(self.size)
        self.f, self.bytes = open(local, "r+b"), 0

    def _get(self, b0, b1):
        """blocks b0..b1-1"""
        s = getattr(self.loc, "s", None)
        if s is None:
            s = self.loc.s = requests.Session()
        lo, hi = b0 * BLOCK, min(b1 * BLOCK, self.size) - 1
        for k in range(12):
            try:
                r = s.get(self.url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=(20, 60))
                if r.status_code == 206 and len(r.content) == hi - lo + 1:
                    break
                err = r.status_code
            except requests.RequestException as e:
                err = type(e).__name__
            time.sleep(min(30, 1.5 ** k))
        else:
            raise RuntimeError(f"range {lo}-{hi} failed: {err}")
        with self.lock:
            self.f.seek(lo)
            self.f.write(r.content)
            self.have[b0:b1] = True
            self.bytes += len(r.content)

    def need(self, b):
        """missing blocks -> runs of at most 4 blocks"""
        b = np.unique(b)
        b = b[~self.have[b]]
        runs = []
        for x in b:
            if runs and runs[-1][1] == x and x - runs[-1][0] < 4:
                runs[-1][1] = int(x) + 1
            else:
                runs.append([int(x), int(x) + 1])
        return runs

    def save(self):
        with self.lock:
            self.f.flush()
            np.save(self.mapf, self.have)

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        for a, b in self.need(np.arange(self.pos // BLOCK, (self.pos + n - 1) // BLOCK + 1)):
            self._get(a, b)
        with self.lock:
            self.f.seek(self.pos)
            buf[:n] = self.f.read(n)
        self.pos += n
        return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=FILES, required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--windows", type=int, default=25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop early with the episodes complete by then")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    R = Remote(BASE + FILES[a.split], out / f"{a.split}_sparse.h5")
    print(f"{FILES[a.split]}: {R.size / 1e9:.2f} GB", flush=True)
    with h5py.File(R, "r") as h:
        off, ln = h["ep_offset"][:], h["ep_len"][:]
        print({k: (v.shape, str(v.dtype), v.chunks) for k, v in h.items() if isinstance(v, h5py.Dataset)}, flush=True)
        T = int(ln.min()) // SKIP
        W = a.episodes // a.windows                                        # evenly spaced windows of W consecutive episodes
        first = (np.arange(a.windows) * (len(off) - W) / max(1, a.windows - 1)).astype(int)
        first = first[np.random.default_rng(0).permutation(a.windows)]     # an early stop still covers the whole file
        keys = ("pixels", "action", "qpos", "qvel", "xy")
        print(f"{len(off)} episodes of {ln.min()}-{ln.max()} steps, T {T}; {a.windows} windows of {W}", flush=True)
        n = a.windows * W
        px = np.lib.format.open_memmap(out / f"{a.split}_px.npy", "w+", np.uint8, (n, T, 64, 64, 3))
        low = {k: np.zeros((n, T) + s, np.float32) for k, s in (("action", (40,)), ("qpos", (15,)), ("qvel", (14,)), ("xy", (2,)))}
        eps, done, per = [], 0, R.size / len(off) / BLOCK                  # blocks per episode
        with ThreadPoolExecutor(a.threads) as ex:
            for w, f in enumerate(first, 1):
                b0, b1 = max(0, int((f - 8) * per)), min(R.n, int((f + W + 8) * per) + 1)
                list(ex.map(lambda r: R._get(*r), R.need(np.arange(b0, b1))))
                got = R.bytes
                for e in range(f, f + W):                                  # what lies outside the window is fetched on demand
                    o, j = int(off[e]), done
                    px[j] = h["pixels"][o:o + T * SKIP][::SKIP]
                    low["action"][j] = np.nan_to_num(h["action"][o:o + T * SKIP]).reshape(T, -1)
                    for k in ("qpos", "qvel", "xy"):
                        low[k][j] = h[k][o:o + T * SKIP][::SKIP]
                    eps.append(e)
                    done += 1
                R.save()
                m = (time.time() - t0) / 60
                print(f"window {w}/{a.windows} (episodes {f}-{f + W - 1}): {done} episodes, {R.bytes / 1e9:.2f} GB, {m:.1f} min, "
                      f"{R.bytes / 1e6 / m / 60:.1f} MB/s, on demand {(R.bytes - got) / 1e6:.0f} MB", flush=True)
                if a.max_minutes and m > a.max_minutes:
                    break
        px.flush()
        np.savez(out / f"{a.split}.npz", episodes=np.array(eps), done=done, T=T, **{k: v[:done] for k, v in low.items()})
        (out / f"{a.split}_meta.json").write_text(json.dumps(dict(file=FILES[a.split], bytes=R.size, episodes=int(done), of=int(len(off)), T=T,
                                                                  windows=w, episodes_per_window=W, minutes=round((time.time() - t0) / 60, 1))))
    print(f"DONE {a.split}: {done} episodes x {T} states", flush=True)


if __name__ == "__main__":
    main()
