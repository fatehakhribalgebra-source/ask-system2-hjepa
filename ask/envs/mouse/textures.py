# Copied from envs/mouse/textures.py @ mouse-env-2026-12-09 3566c2a (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Procedural painted textures for the mouse world (9 Dec 2026).

Every texture is drawn with NumPy from a fixed seed, written once as PNG into a cache folder and loaded by MuJoCo.
Wall themes are murals (forest, mountains, sunset, sea, flowers, night sky, ...) so that each zone of the maze looks
different: the place is in the walls, which DINOv2 sees well (unlike floor colour, which it mostly ignores).
"""
from pathlib import Path

import numpy as np
from PIL import Image

S = 256  # texture side (pixels)


def _grid(h=S, w=S):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return x / w, y / h


def _noise(rng, h=S, w=S, scale=8, octaves=4):
    """Smooth value noise in [0, 1] (bilinear-upsampled random grids, summed over octaves). Tileable enough."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = scale * 2 ** o
        g = rng.random((n + 1, n + 1)).astype(np.float32)
        g[-1], g[:, -1] = g[0], g[:, 0]
        img = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        out += amp * np.asarray(img, np.float32) / 255
        tot += amp
        amp *= 0.5
    return out / tot


def _lerp(c1, c2, t):
    c1, c2 = np.asarray(c1, np.float32), np.asarray(c2, np.float32)
    return c1 + (c2 - c1) * t[..., None]


def _disc(img, cx, cy, r, col, soft=0.0):
    x, y = _grid(*img.shape[:2])
    d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    m = np.clip((r - d) / max(soft, 1e-4), 0, 1) if soft else (d < r).astype(np.float32)
    img[:] = img * (1 - m[..., None]) + np.asarray(col, np.float32) * m[..., None]


def _rect(img, x0, y0, x1, y1, col):
    h, w = img.shape[:2]
    img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = col


# ------------------------------------------------------------------------------------------------ wall murals
# Image row 0 is the TOP of the wall (MuJoCo maps the texture's v axis upward on vertical box faces after flipud).
def forest(rng):
    x, y = _grid()
    img = _lerp((120, 180, 240), (200, 230, 250), y)                         # sky
    hill = 0.55 + 0.08 * np.sin(x * 2 * np.pi * 2 + rng.random() * 6)
    img[y > hill] = _lerp((70, 140, 60), (40, 90, 35), y)[y > hill]
    for _ in range(9):
        cx, base = rng.random(), 0.6 + 0.3 * rng.random()
        _rect(img, cx - 0.012, base - 0.18, cx + 0.012, base, (90, 60, 30))
        _disc(img, cx, base - 0.22, 0.06 + 0.04 * rng.random(), (30 + 40 * rng.random(), 110 + 60 * rng.random(), 40))
    return img


def mountains(rng):
    x, y = _grid()
    img = _lerp((250, 200, 140), (150, 120, 200), 1 - y)
    for k, col in enumerate([(110, 90, 150), (80, 70, 120), (50, 60, 90)]):
        peak = 0.35 + 0.15 * k + 0.12 * np.abs(((x * (2 + k) + rng.random()) % 1) - 0.5) * 2
        img[y > peak] = col
    snow = (y > 0.33) & (y < 0.40) & (np.abs(((x * 2 + 0.3) % 1) - 0.5) < 0.08)
    img[snow] = (245, 245, 250)
    return img


def sunset(rng):
    x, y = _grid()
    img = _lerp((255, 120, 60), (255, 220, 120), y)
    _disc(img, 0.5, 0.6, 0.18, (255, 240, 180), soft=0.02)
    img[y > 0.65] = _lerp((200, 80, 60), (60, 30, 50), (y - 0.65) / 0.35)[y > 0.65]
    for i in range(6):                                                       # birds
        cx, cy = rng.random(), 0.15 + 0.3 * rng.random()
        _rect(img, cx - 0.02, cy, cx + 0.02, cy + 0.006, (40, 20, 30))
    return img


def sea(rng):
    x, y = _grid()
    img = _lerp((140, 200, 240), (220, 240, 255), y * 2)
    w = y > 0.45 + 0.03 * np.sin(x * 2 * np.pi * 3)
    stripes = 0.5 + 0.5 * np.sin((y * 30 + np.sin(x * 2 * np.pi * 2) * 2) * np.pi)
    img[w] = _lerp((20, 80, 160), (60, 150, 210), stripes)[w]
    for i in range(3):                                                       # sails
        cx = rng.random()
        _rect(img, cx - 0.03, 0.30, cx + 0.03, 0.45, (250, 250, 250))
    return img


def flowers(rng):
    x, y = _grid()
    img = _lerp((60, 150, 60), (90, 180, 70), _noise(rng, scale=4))
    for _ in range(40):
        cx, cy, r = rng.random(), rng.random(), 0.02 + 0.025 * rng.random()
        col = [(240, 80, 120), (250, 220, 60), (180, 100, 230), (255, 255, 255), (255, 140, 40)][rng.integers(5)]
        for a in range(5):
            _disc(img, cx + r * np.cos(a * 1.257), cy + r * np.sin(a * 1.257), r * 0.7, col)
        _disc(img, cx, cy, r * 0.5, (250, 200, 40))
    return img


def night(rng):
    x, y = _grid()
    img = _lerp((10, 15, 50), (40, 40, 100), y)
    for _ in range(120):
        _disc(img, rng.random(), rng.random() * 0.8, 0.003 + 0.004 * rng.random(), (255, 255, 220))
    _disc(img, 0.75, 0.2, 0.09, (240, 240, 210))
    _disc(img, 0.79, 0.18, 0.08, (25, 28, 70))                                # crescent
    img[y > 0.85] = (20, 30, 25)
    return img


def brick(rng):
    x, y = _grid()
    img = np.zeros((S, S, 3), np.float32) + (200, 190, 180)
    rows = 8
    for r in range(rows):
        off = 0.5 * (r % 2)
        for c in range(-1, 5):
            x0 = (c + off) / 4 + 0.01
            col = np.array((170, 60, 45)) * (0.8 + 0.4 * rng.random())
            _rect(img, max(x0, 0), r / rows + 0.01, min(x0 + 0.23, 1), (r + 1) / rows - 0.01, col)
    return img


def stripes(rng):
    x, y = _grid()
    t = ((x + y) * 8) % 1 < 0.5
    img = np.where(t[..., None], np.float32((250, 200, 30)), np.float32((30, 30, 40)))
    return img


def rainbow(rng):
    x, y = _grid()
    img = _lerp((180, 220, 255), (240, 250, 255), y)
    d = np.sqrt((x - 0.5) ** 2 + (y - 1.1) ** 2)
    cols = [(230, 40, 40), (250, 140, 30), (250, 230, 40), (60, 190, 70), (50, 110, 230), (140, 60, 200)]
    for i, c in enumerate(cols):
        m = (d > 0.55 + 0.05 * i) & (d < 0.6 + 0.05 * i)
        img[m] = c
    for _ in range(3):
        cx, cy = rng.random(), 0.15 + 0.2 * rng.random()
        for k in range(3):
            _disc(img, cx + 0.05 * k, cy, 0.05, (255, 255, 255))
    return img


def checker(rng):
    x, y = _grid()
    t = ((x * 6).astype(int) + (y * 6).astype(int)) % 2 == 0
    return np.where(t[..., None], np.float32((150, 60, 170)), np.float32((240, 235, 245)))


def dots(rng):
    img = np.zeros((S, S, 3), np.float32) + (40, 170, 170)
    for i in range(6):
        for j in range(6):
            _disc(img, (i + 0.5) / 6, (j + 0.5) / 6, 0.05, (250, 120, 100) if (i + j) % 2 else (255, 240, 200))
    return img


def planks(rng):
    x, y = _grid()
    n = _noise(rng, scale=2)
    grain = 0.5 + 0.5 * np.sin((x * 40 + n * 6) * np.pi)
    img = _lerp((120, 75, 40), (170, 115, 65), grain)
    for k in range(1, 6):
        _rect(img, k / 6 - 0.004, 0, k / 6 + 0.004, 1, (70, 45, 25))
    return img


WALL_THEMES = [forest, mountains, sunset, sea, flowers, night, brick, stripes, rainbow, checker, dots, planks]


# ----------------------------------------------------------------------------------------------- other surfaces
def grass(rng):
    n = _noise(rng, scale=6, octaves=5)
    img = _lerp((70, 120, 45), (120, 170, 70), n)
    speck = rng.random((S, S)) < 0.02
    img[speck] = (160, 190, 90)
    return img


def dirt(rng):
    return _lerp((120, 95, 65), (165, 135, 95), _noise(rng, scale=5, octaves=5))


def bark(rng):
    x, y = _grid()
    n = _noise(rng, scale=3)
    v = 0.5 + 0.5 * np.sin((x * 25 + n * 5) * np.pi)
    return _lerp((60, 40, 25), (115, 80, 50), v)


def leaves(rng):
    n = _noise(rng, scale=10, octaves=4)
    return _lerp((25, 80, 30), (90, 160, 60), n)


def foliage(rng):
    """Light grey leaf noise: coloured per zone through the geom's rgba."""
    n = _noise(rng, scale=10, octaves=4)
    v = 150 + 105 * n
    return np.stack([v, v, v], -1)


def autumn(rng):
    n = _noise(rng, scale=10, octaves=4)
    return _lerp((170, 60, 20), (240, 170, 40), n)


def rock(rng):
    n = _noise(rng, scale=6, octaves=5)
    return _lerp((95, 95, 100), (175, 170, 165), n)


def cheese(rng):
    img = np.zeros((S, S, 3), np.float32) + (250, 205, 60)
    for _ in range(14):
        _disc(img, rng.random(), rng.random(), 0.03 + 0.05 * rng.random(), (215, 160, 30))
    return img


def cue_red(rng):
    return np.zeros((S, S, 3), np.float32) + (220, 30, 30)


def cue_blue(rng):
    return np.zeros((S, S, 3), np.float32) + (30, 60, 220)


OTHER = dict(grass=grass, dirt=dirt, bark=bark, leaves=leaves, foliage=foliage, autumn=autumn, rock=rock, cheese=cheese,
             cue_red=cue_red, cue_blue=cue_blue)


def build_all(folder, seed=0):
    """Write every texture as PNG into `folder` (skipped if already there). Returns {name: filename}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    items = [(f.__name__, f) for f in WALL_THEMES] + list(OTHER.items())
    for k, (name, fn) in enumerate(items):
        f = folder / f"{name}.png"
        if not f.exists():
            img = fn(np.random.default_rng(seed * 1000 + k))
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(f)
        out[name] = f.name
    return out


if __name__ == "__main__":
    import sys
    print(build_all(sys.argv[1] if len(sys.argv) > 1 else "textures_preview"))
