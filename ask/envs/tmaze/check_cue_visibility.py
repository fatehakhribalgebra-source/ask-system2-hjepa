# Copied from envs/tmaze/check_cue_visibility.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""T1 check: the cue must not be visible from H, and must be visible at C.

Counts cue pixels (cue shown minus cue hidden, same state) at 64 px over seeded resets at H, and at points along the
centre arm. Writes docs/notes/cue_visibility.json.

    python ask/envs/tmaze/check_cue_visibility.py
"""
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from ask.envs.tmaze.tmaze_env import CUES, PLACE_IJ, ij_to_xy, make_tmaze_env  # noqa: E402


def cue_pixels(env, cue):
    g = env.model.geom(f"cue_{cue}").id
    env.model.geom_rgba[g, 3] = 1.0
    on = env.render().astype(int)
    env.model.geom_rgba[g, 3] = 0.0
    off = env.render().astype(int)
    env.model.geom_rgba[g, 3] = 1.0
    return int((np.abs(on - off).sum(-1) > 30).sum())


def main(out="docs/notes/cue_visibility.json", n=50):
    env = make_tmaze_env(size=64)
    res = {}
    for cue in CUES:
        at_h = []
        for s in range(n):                                       # the reset state itself (H, with reset noise)
            env.reset(seed=s, options=dict(game="tmaze", cue=cue))
            at_h.append(cue_pixels(env, cue))
            for _ in range(5):                                   # and after the camera settled
                env.step(np.zeros(8))
            at_h.append(cue_pixels(env, cue))
        along = {}
        env.reset(seed=0, options=dict(game="tmaze", cue=cue))
        h, c = ij_to_xy(PLACE_IJ["H"]), ij_to_xy(PLACE_IJ["C"])
        for d in (0.0, 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0):   # metres from H toward C
            env.set_xy(h + [0, d])
            mujoco.mj_forward(env.model, env.data)
            for _ in range(5):
                env.step(np.zeros(8))
            along[f"{d:g}"] = cue_pixels(env, cue)
        res[cue] = dict(at_H_max=max(at_h), at_H_nonzero=int(np.sum(np.array(at_h) > 0)), at_H_samples=len(at_h),
                        pixels_by_metres_from_H=along)
        print(cue, res[cue])
    env.close()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    ok = all(r["at_H_max"] == 0 and r["pixels_by_metres_from_H"]["8"] > 20 for r in res.values())
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
