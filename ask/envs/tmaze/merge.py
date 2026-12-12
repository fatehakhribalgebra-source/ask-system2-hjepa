# Copied from envs/tmaze/merge.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Merge collector part files into the single H5 that H-JEPA's HDF5Dataset reads (run sheet T4, section 9).

    python ask/envs/tmaze/merge.py --out-dir D --name tmaze_cue_food_64

Parts `D/<name>.part-*.h5` are taken in seed order and streamed in blocks of rows (never a whole part in RAM).
`ep_idx` is renumbered globally; `ep_offset` / `ep_len` are rebuilt. The parts are kept.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import h5py  # noqa: E402
import numpy as np  # noqa: E402

from ask.envs.tmaze.collect import STEP_KEYS, open_part  # noqa: E402

BLOCK = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    parts = sorted(glob.glob(os.path.join(a.out_dir, f"{a.name}.part-*.h5")))
    if not parts:
        sys.exit(f"no parts {a.name}.part-*.h5 in {a.out_dir}")
    out_path = os.path.join(a.out_dir, f"{a.name}.h5")
    if os.path.exists(out_path):
        sys.exit(f"{out_path} exists; remove it first")
    with h5py.File(parts[0], "r") as p0:
        size = int(p0.attrs["image_size"])
    out, _, rows = open_part(out_path, size)
    eps = 0
    seen_seeds = set()
    for path in parts:
        with h5py.File(path, "r") as p:
            n_ep = p["ep_len"].shape[0]
            if n_ep == 0:
                continue
            n_rows = int(p["ep_offset"][-1] + p["ep_len"][-1])
            seeds = p["ep_seed"][p["ep_offset"][:]]
            dup = seen_seeds.intersection(seeds.tolist())
            if dup:
                sys.exit(f"{path}: seeds already merged from another part: {sorted(dup)[:5]}")
            seen_seeds.update(seeds.tolist())
            for k in ["pixels"] + list(STEP_KEYS):
                out[k].resize(rows + n_rows, axis=0)
                for s in range(0, n_rows, BLOCK):
                    e = min(s + BLOCK, n_rows)
                    block = p[k][s:e]
                    if k == "ep_idx":
                        block = block + eps
                    out[k][rows + s: rows + e] = block
            m = out["ep_len"].shape[0]
            out["ep_offset"].resize(m + n_ep, axis=0)
            out["ep_len"].resize(m + n_ep, axis=0)
            out["ep_offset"][m:] = p["ep_offset"][:] + rows
            out["ep_len"][m:] = p["ep_len"][:]
            rows += n_rows
            eps += n_ep
            print(f"merged {os.path.basename(path)}: {n_ep} episodes, {n_rows} rows", flush=True)
    out.close()
    print(f"wrote {out_path}: {eps} episodes, {rows} rows, {os.path.getsize(out_path) / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
