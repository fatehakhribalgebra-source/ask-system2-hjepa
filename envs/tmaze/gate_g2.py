"""Gate G2 (protocol 3.3, run sheet T3): five episodes as videos at 64 px (upscaled x4) and 224 px.

    python tools/capped.py -- python envs/tmaze/gate_g2.py

Episodes (11 Dec): red + baited A going H->C->A; amber + baited B going H->C->B; red + baited A entering B (ring);
colour game correct choice; colour game wrong choice.
Each episode is run twice with the same seed, once per image size (the env and the expert are fully seeded, so both
runs must give the same trajectory; this is checked). Writes docs/notes/video/*.mp4, docs/notes/g2_results.json and
a contact sheet docs/notes/img/g2_keyframes.png.

Numeric checks (looking at the videos is still required):
- cue not visible at H (first 64 px frame) and visible at C: cue-coloured pixels per frame;
- food visible at the arm end: not counted here (the pale background outside the walls is white too); see the T1
  food-visibility measurement (with food minus without) and look at the key frames;
- eating obvious at 64 px: mean absolute frame change from the frame before eating;
- ant still while eating: torso xy drift in the first 5 eating steps (momentum) and after;
- stored actions zero while eating (and while the wrong ring shows), from the step after the one that started it.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from envs.tmaze.expert import Expert, walk_to  # noqa: E402
from envs.tmaze.tmaze_env import JUNCTION_IJ, PLACE_IJ, ball_xy, ij_to_xy, make_tmaze_env  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
MAX_STEPS = 400

EPISODES = [   # 11 Dec run sheet T3; all start at H
    dict(name="1_red_baitA_HCA", seed=101, options=dict(game="tmaze", cue="red", context="A", food_shown=True),
         route=[("ij", PLACE_IJ["C"]), ("ij", PLACE_IJ["A"])]),
    dict(name="2_amber_baitB_HCB", seed=102, options=dict(game="tmaze", cue="amber", context="B", food_shown=True),
         route=[("ij", PLACE_IJ["C"]), ("ij", PLACE_IJ["B"])]),
    dict(name="3_red_baitA_wrong_arm_HCB", seed=103,          # enters the empty arm: grey ring, episode ends
         options=dict(game="tmaze", cue="red", context="A", food_shown=True),
         route=[("ij", PLACE_IJ["C"]), ("ij", PLACE_IJ["B"])]),
    # rule: the centre ball is red -> the left ball is correct
    dict(name="4_colour_correct", seed=104,
         options=dict(game="colour", ball_colours=("blue", "red", "green"), outcome="rule"),
         route=[("ij", JUNCTION_IJ), ("xy", ball_xy("left"))]),
    dict(name="5_colour_wrong", seed=105,
         options=dict(game="colour", ball_colours=("blue", "red", "green"), outcome="rule"),
         route=[("ij", JUNCTION_IJ), ("xy", ball_xy("right"))]),
]


def run(env, expert, ep):
    """Returns per-step records; frame 0 is the reset frame."""
    ob, info = env.reset(seed=ep["seed"], options=ep["options"])
    expert.set_seed(ep["seed"])
    rec = dict(frames=[ob], xy=[info["xy"]], action=[np.zeros(8, np.float32)], eating=[False], wrong=[False],
               outcome=[-1])
    term = [False]

    def on_step(ob, info):
        rec["frames"].append(ob)
        rec["xy"].append(info["xy"])
        rec["action"].append(info["action"])
        rec["eating"].append(info["eating"])
        rec["wrong"].append(info["wrong"])
        rec["outcome"].append(info["outcome"])

    steps = 0
    goal_xy = None
    for kind, g in ep["route"]:
        goal_xy = np.asarray(ij_to_xy(g) if kind == "ij" else g, float)
        r = walk_to(env, expert, goal_xy=goal_xy, max_steps=MAX_STEPS - steps, on_step=on_step)
        steps += r["steps"]
        if r["terminated"] or r["flipped"]:
            term[0] = r["terminated"]
            break
    # stay at the last goal until the episode ends (eating / choice) or the step limit
    while ep.get("stay", True) and not term[0] and steps < MAX_STEPS:
        ob, _, terminated, _, info = env.step(expert.act(env, goal_xy))
        on_step(ob, info)
        steps += 1
        term[0] = terminated
    rec["terminated"] = term[0]
    return {k: (np.array(v) if k != "terminated" else v) for k, v in rec.items()}


def _still(r, mask, what):
    """The flag is set on the step whose action triggered the event (the expert's last step); every action applied
    after that, while the event lasts, must be zero. Drift is split into the first 5 steps (walking momentum dying
    out under zero torque) and the rest."""
    idx = np.flatnonzero(mask)
    xy = r["xy"][idx]
    return {
        f"actions_zero_after_{what}_started": bool(np.all(r["action"][idx[1:]] == 0)),
        f"drift_first_5_steps_{what}_m": round(float(np.linalg.norm(xy[5] - xy[0])), 3),
        f"drift_after_step_5_{what}_m": round(float(np.linalg.norm(xy[-1] - xy[5])), 3),
    }


def checks(r64, r224, ep):
    eat = r64["eating"]
    wrong = r64["wrong"]
    out = dict(steps=int(len(eat) - 1), terminated=bool(r64["terminated"]),
               same_trajectory_64_vs_224=bool(len(r64["xy"]) == len(r224["xy"]) and
                                              np.allclose(r64["xy"], r224["xy"], atol=1e-6)))
    if ep["options"]["game"] == "tmaze":
        fr = r64["frames"].astype(int)
        if ep["options"]["cue"] == "red":
            cue_px = np.sum((fr[..., 0] > 170) & (fr[..., 1] < 70) & (fr[..., 2] < 70), axis=(1, 2))
        else:
            cue_px = np.sum((fr[..., 0] > 200) & (fr[..., 1] > 120) & (fr[..., 2] < 60), axis=(1, 2))
        ev = np.flatnonzero(eat | wrong)
        k_ev = int(ev[0]) if len(ev) else len(fr)              # the eating flash can look cue-coloured: stop before
        out["cue_pixels_first_frame_64"] = int(cue_px[0])      # at H: must be 0
        out["cue_pixels_max_before_outcome_64"] = int(cue_px[:k_ev].max())   # at C: must be clearly > 0
    if eat.any():
        k = int(np.argmax(eat))                   # first eating step
        before = r64["frames"][k - 1].astype(int)
        out["eating_steps"] = int(eat.sum())
        out["mean_abs_frame_change_at_eating_64"] = round(float(np.abs(r64["frames"][k + 5].astype(int) -
                                                                       before).mean()), 1)
        out.update(_still(r64, eat, "eating"))
    if wrong.any():
        out["wrong_steps"] = int(wrong.sum())
        out.update(_still(r64, wrong, "wrong"))
    out["outcome"] = {-1: "none", 0: "wrong", 1: "correct"}[int(r64["outcome"][-1])]
    return out


def save_videos(name, r64, r224, vdir):
    big = np.kron(r64["frames"], np.ones((1, 4, 4, 1), dtype=np.uint8))
    imageio.mimwrite(os.path.join(vdir, f"{name}_64x4.mp4"), list(big), fps=10, quality=8, macro_block_size=16)
    imageio.mimwrite(os.path.join(vdir, f"{name}_224.mp4"), list(r224["frames"]), fps=10, quality=8,
                     macro_block_size=16)


def keyframes(results):
    """One row per episode, 64 px x3: start, half-way, frame before the event, 5 steps into it, last frame."""
    s, rows = 3 * 64, []
    for name, r in results:
        n = len(r["frames"])
        ev = np.flatnonzero(r["eating"] | r["wrong"])
        k = int(ev[0]) if len(ev) else n - 1
        idx = [0, k // 2, max(k - 1, 0), min(k + 5, n - 1), n - 1]
        rows.append((name, [np.kron(r["frames"][i], np.ones((3, 3, 1), np.uint8)) for i in idx], idx))
    img = Image.new("RGB", (5 * s + 170, len(rows) * (s + 4)), "white")
    d = ImageDraw.Draw(img)
    for r_i, (name, fr, idx) in enumerate(rows):
        y = r_i * (s + 4)
        d.text((4, y + 4), name, fill="black")
        d.text((4, y + 20), "steps " + ", ".join(map(str, idx)), fill="black")
        for c, f in enumerate(fr):
            img.paste(Image.fromarray(f), (170 + c * s, y))
    return img


def main():
    vdir = os.path.join(ROOT, "docs", "notes", "video")
    os.makedirs(vdir, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "docs", "notes", "img"), exist_ok=True)
    envs = {s: make_tmaze_env(size=s) for s in (64, 224)}
    envs[64].reset(seed=0)
    expert = Expert(envs[64], sigma=0.2, seed=0)
    results, report = [], {}
    for ep in EPISODES:
        r64 = run(envs[64], expert, ep)
        r224 = run(envs[224], expert, ep)
        save_videos(ep["name"], r64, r224, vdir)
        report[ep["name"]] = c = checks(r64, r224, ep)
        results.append((ep["name"], r64))
        print(ep["name"], json.dumps(c), flush=True)
    keyframes(results).save(os.path.join(ROOT, "docs", "notes", "img", "g2_keyframes.png"))
    with open(os.path.join(ROOT, "docs", "notes", "g2_results.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
