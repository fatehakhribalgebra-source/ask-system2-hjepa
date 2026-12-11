"""Run sheet T1 check: frames from the 'wide' camera at 64 px (top row, upscaled x4 nearest) and 224 px (bottom).

    python envs/tmaze/render_views.py docs/notes/img/tmaze_views.png
"""
import os
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from envs.tmaze.tmaze_env import (ARM_DIR, ENTER_STEPS, JUNCTION_IJ, PLACE_IJ, ball_xy, ij_to_xy,  # noqa: E402
                                  make_tmaze_env)

CELL = 256


def frames(size):
    env = make_tmaze_env(size=size)
    out = []

    def tp(xy, settle=3):
        env.set_xy(np.asarray(xy, dtype=float))
        mujoco.mj_forward(env.model, env.data)
        for _ in range(settle):
            ob, *_ = env.step(np.zeros(8))
        return env.render()

    C, A, B = (ij_to_xy(PLACE_IJ[p]) for p in "CAB")
    env.reset(seed=1, options=dict(game="tmaze", cue="red", context="A", food_shown=True))
    out.append(("T: at H (red trial)", env.render()))                # default start = H; the cue must NOT show
    out.append(("T: red cue at C", tp(C - [0, 2.0])))
    out.append(("T: food at A", tp(A + [2.0, 0])))
    tp(A + [0.3, 0], settle=1)
    for _ in range(ENTER_STEPS + 14):                                 # enter A (10 steps), then eat
        env.step(np.zeros(8))
    out.append(("T: eating at A", env.render()))
    env.reset(seed=2, options=dict(game="tmaze", cue="amber", context="A", food_shown=True))
    out.append(("T: amber cue at C", tp(C - [0, 2.0])))
    tp(B - [0.3, 0], settle=ENTER_STEPS + 4)                          # B is empty: enter -> grey ring
    out.append(("T: no food ring at B", env.render()))

    bc = ("red", "green", "blue")
    env.reset(seed=2, options=dict(game="colour", ball_colours=bc, outcome="rule"))
    out.append(("C: at H, 3 balls", tp(ij_to_xy(JUNCTION_IJ))))
    for arm, colour in zip(("left", "centre", "right"), bc):
        xy = ball_xy(arm) - 2.5 * np.array(ARM_DIR[arm])
        out.append((f"C: {colour} ball ({arm})", tp(xy)))
    tp(ball_xy("left"), settle=12)                                    # chosen, wrong (centre green -> centre)
    out.append(("C: wrong ring", env.render()))
    env.close()
    return out


def tile(img, size):
    if size == 64:
        return np.kron(img, np.ones((4, 4, 1), dtype=img.dtype))
    pad = (CELL - size) // 2
    return np.pad(img, ((pad, CELL - size - pad), (pad, CELL - size - pad), (0, 0)), constant_values=255)


def main(path):
    rows = {s: frames(s) for s in (64, 224)}
    labels = [l for l, _ in rows[64]]
    n = len(labels)
    top = 22
    sheet = Image.new("RGB", (n * CELL, top + 2 * CELL + 4), "white")
    d = ImageDraw.Draw(sheet)
    for k, lab in enumerate(labels):
        d.text((k * CELL + 4, 5), lab, fill="black")
        sheet.paste(Image.fromarray(tile(rows[64][k][1], 64)), (k * CELL, top))
        sheet.paste(Image.fromarray(tile(rows[224][k][1], 224)), (k * CELL, top + CELL + 4))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sheet.save(path)
    print("saved", path, sheet.size)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/notes/img/tmaze_views.png")
