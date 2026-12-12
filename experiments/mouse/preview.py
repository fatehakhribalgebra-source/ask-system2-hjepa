# Copied from experiments/mouse/preview.py @ mouse-env-2026-12-09 3566c2a (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Render a contact sheet of the mouse world: overview, chase view, top view and the mouse's own view (ego), also
while it eats (celebration). Drives the mouse to the nearest food along the maze path.

python experiments/mouse/preview.py --out results/mouse/preview
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageDraw

from ask.envs.mouse.world import MouseWorld


def drive_to(env, target_xy):
    """Pure-pursuit along the BFS cell path: action (forward, turn)."""
    lay = env.lay
    here = lay.cell_of(env.mouse_xy())
    path = lay.path(here, lay.cell_of(target_xy))
    wp = lay.centre(*path[1]) if len(path) > 1 else target_xy
    if len(path) <= 2:
        wp = target_xy
    d = wp - env.mouse_xy()
    err = (np.arctan2(d[1], d[0]) - env.mouse_yaw() + np.pi) % (2 * np.pi) - np.pi
    return np.array([np.clip(np.cos(err), 0, 1) * 0.9, np.clip(2.0 * err, -1, 1)])


def label(img, text):
    im = Image.fromarray(img)
    ImageDraw.Draw(im).text((4, 4), text, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="maze")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--out", default="results/mouse/preview")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    env = MouseWorld(layout=a.layout, seed=a.seed, size=a.size, views=())
    print(f"geoms {env.model.ngeom}, bodies {env.model.nbody}", flush=True)
    env.reset(seed=1)
    Image.fromarray(env.render("overview", size=640)).save(out / "overview.png")
    rows, frames = [], []
    shots = {0, 40, 120}
    t = 0
    eat_seen = 0
    while t < 1500 and eat_seen < 3:
        act = [i for i in range(env.n_food) if env.food_active[i]]
        food_xy = [env.data.mocap_pos[env.food_mocap[i]][:2] for i in act]
        tgt = min(food_xy, key=lambda f: len(env.lay.path(env.lay.cell_of(env.mouse_xy()), env.lay.cell_of(f))))
        _, info = env.step(drive_to(env, tgt))
        t += 1
        if info["food_eaten"]:
            print(f"step {t}: food eaten at {env.mouse_xy().round(2)}", flush=True)
        if env.eat_t in (3, 12, 24):
            eat_seen += env.eat_t == 24
            rows.append([label(env.render(v), f"{v} eating t={env.eat_t}") for v in ("ego", "chase", "top")])
        elif t in shots:
            rows.append([label(env.render(v), f"{v} step {t}") for v in ("ego", "chase", "top")])
        if t % 3 == 0:
            frames.append(np.concatenate([env.render(v) for v in ("ego", "chase")], 1))
    sheet = np.concatenate([np.concatenate(r, 1) for r in rows[:9]], 0)
    Image.fromarray(sheet).save(out / "sheet.png")
    import imageio
    imageio.mimsave(out / "walk.mp4", frames, fps=20)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
