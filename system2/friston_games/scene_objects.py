"""Objects drawn into the top-down PointMaze view (fateh, Dec 14: 'the food and shapes'): two foods (apple, cheese)
and two shapes (blue triangle, purple star), painted at a place in the 224 x 224 frame, about one maze cell wide, so
the maze and the ball stay in view (a colour screen covered the whole view). Pixel position of a maze point is found
once by rendering the ball at known points and fitting x_px, y_px linearly in the maze coordinates."""
import numpy as np
from PIL import Image, ImageDraw

OBJECTS = ('apple', 'cheese', 'triangle', 'star')
OBJ_RGB = dict(apple='#d8262b', cheese='#f4c430', triangle='#2f6fe0', star='#8e3fd6')


def ball_px(img):
    """centroid of the green ball in a frame"""
    a = img.astype(int); m = (a[..., 1] > 140) & (a[..., 0] < 120) & (a[..., 2] < 120)
    ys, xs = np.nonzero(m); return np.array([xs.mean(), ys.mean()])


def fit_pixel_map(image_fn, pts):
    """image_fn(xy) -> frame; returns A (3x2) with [x, y, 1] @ A = pixel (x_px, y_px)"""
    X = np.c_[np.asarray(pts, float), np.ones(len(pts))]
    Y = np.stack([ball_px(image_fn(p)) for p in pts])
    return np.linalg.lstsq(X, Y, rcond=None)[0]


def draw(img, obj, c, cell, ss=4):
    """paint obj centred at pixel c with diameter ~ cell px (supersampled ss x, then shrunk) onto a copy of img"""
    H, W = img.shape[:2]; r = cell * 0.62
    x0, y0 = int(max(0, c[0] - r - 3)), int(max(0, c[1] - r - 3)); x1, y1 = int(min(W, c[0] + r + 4)), int(min(H, c[1] + r + 4))
    patch = Image.fromarray(img[y0:y1, x0:x1]).resize(((x1 - x0) * ss, (y1 - y0) * ss), Image.NEAREST)
    d = ImageDraw.Draw(patch); cx, cy, R = (c[0] - x0) * ss, (c[1] - y0) * ss, r * ss
    k = '#1a1a1a'; lw = max(1, int(ss * 0.8))
    if obj == 'apple':
        d.ellipse([cx - R * .85, cy - R * .7, cx + R * .85, cy + R * .95], fill=OBJ_RGB['apple'], outline=k, width=lw)
        d.line([cx, cy - R * .65, cx + R * .1, cy - R], fill='#5a3a1a', width=lw * 2)
        d.ellipse([cx + R * .1, cy - R * 1.0, cx + R * .6, cy - R * .7], fill='#3fae3c', outline=k, width=lw)
    elif obj == 'cheese':
        d.polygon([(cx - R, cy + R * .7), (cx + R, cy + R * .7), (cx + R, cy - R * .5)], fill=OBJ_RGB['cheese'], outline=k, width=lw)
        for hx, hy, hr in ((.45, .35, .16), (.75, .05, .12), (.15, .5, .1)):
            d.ellipse([cx + R * (hx - hr), cy + R * (hy - hr), cx + R * (hx + hr), cy + R * (hy + hr)], fill='#c99a10')
    elif obj == 'triangle':
        d.polygon([(cx, cy - R), (cx + R * .95, cy + R * .75), (cx - R * .95, cy + R * .75)], fill=OBJ_RGB['triangle'], outline=k, width=lw)
    elif obj == 'star':
        a = np.pi / 2 + np.arange(10) * np.pi / 5; rr = np.where(np.arange(10) % 2 == 0, R, R * .42)
        d.polygon(list(zip(cx + rr * np.cos(a), cy - rr * np.sin(a))), fill=OBJ_RGB['star'], outline=k, width=lw)
    out = img.copy(); out[y0:y1, x0:x1] = np.asarray(patch.resize((x1 - x0, y1 - y0), Image.LANCZOS))
    return out


def draw_ball(img, rgb, c, cell, ss=4):
    """a shaded ball of colour rgb (about one cell wide) centred at pixel c: the three-ball game's ball seen from above"""
    H, W = img.shape[:2]; r = cell * 0.5
    x0, y0 = int(max(0, c[0] - r - 3)), int(max(0, c[1] - r - 3)); x1, y1 = int(min(W, c[0] + r + 4)), int(min(H, c[1] + r + 4))
    patch = Image.fromarray(img[y0:y1, x0:x1]).resize(((x1 - x0) * ss, (y1 - y0) * ss), Image.NEAREST)
    d = ImageDraw.Draw(patch); cx, cy, R = (c[0] - x0) * ss, (c[1] - y0) * ss, r * ss
    rgb = np.array(rgb, float)
    for t in np.linspace(0, 1, 12):                      # dark rim to a light spot up-left
        col = tuple(int(v) for v in np.clip(rgb * (0.6 + 0.4 * t) + (255 - rgb) * 0.35 * t ** 3, 0, 255))
        rr = R * (1 - 0.55 * t); ox, oy = -R * 0.3 * t, -R * 0.3 * t
        d.ellipse([cx + ox - rr, cy + oy - rr, cx + ox + rr, cy + oy + rr], fill=col)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline='#1a1a1a', width=max(1, int(ss * 0.8)))
    out = img.copy(); out[y0:y1, x0:x1] = np.asarray(patch.resize((x1 - x0, y1 - y0), Image.LANCZOS))
    return out


SHAPE_OF = dict(red='triangle', green='square', blue='circle', white='star')   # fateh, Dec 15: 'put different shapes'


def draw_shape(img, rgb, shape, c, cell, ss=4):
    """a flat shape of colour rgb (about one cell wide, dark outline) centred at pixel c: triangle, square, circle or star"""
    H, W = img.shape[:2]; r = cell * 0.55
    x0, y0 = int(max(0, c[0] - r - 3)), int(max(0, c[1] - r - 3)); x1, y1 = int(min(W, c[0] + r + 4)), int(min(H, c[1] + r + 4))
    patch = Image.fromarray(img[y0:y1, x0:x1]).resize(((x1 - x0) * ss, (y1 - y0) * ss), Image.NEAREST)
    d = ImageDraw.Draw(patch); cx, cy, R = (c[0] - x0) * ss, (c[1] - y0) * ss, r * ss
    f, k, lw = tuple(int(v) for v in rgb), '#1a1a1a', max(1, int(ss * 0.8))
    if shape == 'triangle':
        d.polygon([(cx, cy - R), (cx + R * .95, cy + R * .75), (cx - R * .95, cy + R * .75)], fill=f, outline=k, width=lw)
    elif shape == 'square':
        q = R * .78; d.rectangle([cx - q, cy - q, cx + q, cy + q], fill=f, outline=k, width=lw)
    elif shape == 'circle':
        q = R * .85; d.ellipse([cx - q, cy - q, cx + q, cy + q], fill=f, outline=k, width=lw)
    elif shape == 'star':
        a = np.pi / 2 + np.arange(10) * np.pi / 5; rr = np.where(np.arange(10) % 2 == 0, R, R * .42)
        d.polygon(list(zip(cx + rr * np.cos(a), cy - rr * np.sin(a))), fill=f, outline=k, width=lw)
    out = img.copy(); out[y0:y1, x0:x1] = np.asarray(patch.resize((x1 - x0, y1 - y0), Image.LANCZOS))
    return out


def draw_outcome(img, symbol, rgb, c, cell, mode='scene'):
    """scene: a shaded ball; shapes: that colour drawn as its own shape (SHAPE_OF)"""
    return draw_shape(img, rgb, SHAPE_OF[symbol], c, cell) if mode == 'shapes' else draw_ball(img, rgb, c, cell)
