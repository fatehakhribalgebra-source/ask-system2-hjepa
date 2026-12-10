"""Check a collected T-maze dataset (run sheet T4, gate G3).

    python envs/tmaze/check_dataset.py PATH.h5 [--json out.json]

Reports per-episode outcomes, KB per frame, and the share of L1 training windows that contain eating / "wrong".
An L1 window = 8 model steps at frame skip 5 (rows s, s+5, ..., s+35 within one episode), as H-JEPA samples it.
Also checks the format: index consistency, last action NaN, actions zero after eating started, no NaN elsewhere.
"""
import argparse
import json
import os
import sys

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

WIN_STEPS, SKIP = 8, 5


def window_share(flag, offsets, lengths):
    """Share of windows (start rows within an episode, all 8 sampled rows inside it) with any flagged sampled row."""
    span = (WIN_STEPS - 1) * SKIP + 1
    hit = tot = 0
    for o, n in zip(offsets, lengths):
        if n < span:
            continue
        f = flag[o:o + n].astype(bool)
        starts = np.arange(n - span + 1)
        idx = starts[:, None] + SKIP * np.arange(WIN_STEPS)[None, :]
        hit += int(f[idx].any(axis=1).sum())
        tot += len(starts)
    return hit / max(tot, 1), tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--json")
    a = ap.parse_args()
    with h5py.File(a.path, "r") as f:
        off, ln = f["ep_offset"][:], f["ep_len"][:]
        n_rows = int(off[-1] + ln[-1])
        small = {k: f[k][:] for k in f.keys() if k != "pixels"}
        size = int(f.attrs["image_size"])
        pix_shape = f["pixels"].shape
    ep_first = off
    ep_last = off + ln - 1
    game = small["ep_game"][ep_first]
    eat_any = np.array([small["eating"][o:o + n].any() for o, n in zip(off, ln)])
    wrong_any = np.array([small["wrong"][o:o + n].any() for o, n in zip(off, ln)])
    flipped = small["ep_flipped"][ep_first].astype(bool)
    food = small["food_arm"][ep_first]
    outcome = small["outcome"][ep_last]

    # format checks
    fmt = {}
    fmt["index_consistent"] = bool(np.all(off[1:] == off[:-1] + ln[:-1]) and pix_shape[0] == n_rows and
                                   all(v.shape[0] == n_rows for k, v in small.items() if k not in ("ep_offset", "ep_len")))
    act = small["action"]
    fmt["last_action_nan_each_episode"] = bool(np.all(np.isnan(act[ep_last]).all(axis=1)))
    mask_not_last = np.ones(n_rows, bool)
    mask_not_last[ep_last] = False
    fmt["no_nan_action_elsewhere"] = bool(not np.isnan(act[mask_not_last]).any())
    # actions applied while eating (all eating rows except the first of each eating run) must be zero
    eat = small["eating"].astype(bool)
    first_eat = eat & ~np.r_[False, eat[:-1]]
    rows_zero = eat & ~first_eat & mask_not_last
    fmt["actions_zero_while_eating"] = bool(np.all(act[rows_zero] == 0))
    wr = small["wrong"].astype(bool)
    first_wr = wr & ~np.r_[False, wr[:-1]]
    fmt["actions_zero_while_wrong"] = bool(np.all(act[wr & ~first_wr & mask_not_last] == 0))
    fmt["ep_idx_matches_index"] = bool(all(np.all(small["ep_idx"][o:o + n] == small["ep_idx"][o])
                                           for o, n in zip(off, ln)))
    fmt["step_idx_restarts"] = bool(np.all(small["step_idx"][off] == 0))

    share_eat, n_win = window_share(small["eating"], off, ln)
    share_wrong, _ = window_share(small["wrong"], off, ln)
    t = game == 0
    c = game == 1
    res = dict(
        path=os.path.abspath(a.path), image_size=size, episodes=int(len(ln)), frames=n_rows,
        file_MB=round(os.path.getsize(a.path) / 2**20, 2),
        KB_per_frame=round(os.path.getsize(a.path) / 1024 / n_rows, 3),
        mean_episode_len=round(float(ln.mean()), 1),
        tmaze_episodes=int(t.sum()), colour_episodes=int(c.sum()),
        tmaze_with_food=int((t & (food >= 0)).sum()), tmaze_ate=int((t & eat_any).sum()),
        colour_outcome_correct=int((c & (outcome == 1)).sum()), colour_outcome_wrong=int((c & (outcome == 0)).sum()),
        colour_no_outcome=int((c & (outcome == -1)).sum()),
        flipped=int(flipped.sum()), sigma_05=int((small["ep_sigma"][ep_first] > 0.3).sum()),
        L1_windows=n_win, share_windows_with_eating=round(share_eat, 4), share_windows_with_wrong=round(share_wrong, 4),
        G3_pass=bool(share_eat >= 0.03), format=fmt,
    )
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    ok = all(fmt.values())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
