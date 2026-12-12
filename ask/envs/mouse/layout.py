# Copied from envs/mouse/layout.py @ mouse-env-2026-12-09 3566c2a (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Maze layouts for the mouse world: a big forest maze with corners, curves, loops and clearings, and a T-maze.

A layout is a grid of cells (cell side CELL metres). Between neighbouring cells there is either an opening or a
"wall edge". Wall edges are not drawn as walls: the world fills them with forest (trees, bushes, rocks) and an
invisible barrier. L-shaped turns can be rounded into curves (the outer corner is filled with forest along an arc).
"""
from dataclasses import dataclass, field

import numpy as np

CELL = 1.0


@dataclass
class Layout:
    w: int
    h: int
    # walls[(x, y, d)] for d in 'E' (between (x,y) and (x+1,y)) and 'N' (between (x,y) and (x,y+1)); True = closed
    walls: dict
    rooms: list = field(default_factory=list)       # clearings: (x0, y0, x1, y1) inclusive cell ranges
    curves: list = field(default_factory=list)      # (cx, cy, r, a0, a1) arcs in metres / radians
    places: dict = field(default_factory=dict)      # named cells, e.g. T-maze H, C, A, B

    def open(self, x, y, d):
        """Can the mouse go from cell (x, y) in direction d (N, S, E, W)?"""
        if d == 'E':
            return x + 1 < self.w and not self.walls[(x, y, 'E')]
        if d == 'W':
            return x > 0 and not self.walls[(x - 1, y, 'E')]
        if d == 'N':
            return y + 1 < self.h and not self.walls[(x, y, 'N')]
        return y > 0 and not self.walls[(x, y - 1, 'N')]

    def neighbours(self, x, y):
        step = dict(N=(0, 1), S=(0, -1), E=(1, 0), W=(-1, 0))
        return [(x + step[d][0], y + step[d][1]) for d in "NSEW" if self.open(x, y, d)]

    def centre(self, x, y):
        return np.array([(x + 0.5) * CELL, (y + 0.5) * CELL])

    def cell_of(self, xy):
        return int(np.clip(xy[0] // CELL, 0, self.w - 1)), int(np.clip(xy[1] // CELL, 0, self.h - 1))

    def path(self, a, b):
        """BFS cell path from a to b (list of cells, a first)."""
        prev, q = {a: None}, [a]
        for c in q:
            if c == b:
                break
            for n in self.neighbours(*c):
                if n not in prev:
                    prev[n] = c
                    q.append(n)
        if b not in prev:
            return [a]
        out = [b]
        while out[-1] != a:
            out.append(prev[out[-1]])
        return out[::-1]

    def edges(self):
        """Closed edges as segments ((x0, y0), (x1, y1)) in metres, plus the outer border."""
        segs = []
        for (x, y, d), closed in self.walls.items():
            if not closed:
                continue
            if d == 'E':
                segs.append(((x + 1, y), (x + 1, y + 1)))
            else:
                segs.append(((x, y + 1), (x + 1, y + 1)))
        for x in range(self.w):
            segs += [((x, 0), (x + 1, 0)), ((x, self.h), (x + 1, self.h))]
        for y in range(self.h):
            segs += [((0, y), (0, y + 1)), ((self.w, y), (self.w, y + 1))]
        return [((a[0] * CELL, a[1] * CELL), (b[0] * CELL, b[1] * CELL)) for a, b in segs]


def _all_closed(w, h):
    walls = {}
    for x in range(w):
        for y in range(h):
            if x + 1 < w:
                walls[(x, y, 'E')] = True
            if y + 1 < h:
                walls[(x, y, 'N')] = True
    return walls


def forest_maze(w=10, h=10, seed=0, loops=0.12, rooms=3, curve_p=0.7):
    """Perfect maze by depth-first search, then extra openings (loops), clearings, and rounded turns."""
    rng = np.random.default_rng(seed)
    walls = _all_closed(w, h)
    seen, stack = {(0, 0)}, [(0, 0)]
    while stack:
        x, y = stack[-1]
        nb = [(nx, ny) for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
              if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in seen]
        if not nb:
            stack.pop()
            continue
        nx, ny = nb[rng.integers(len(nb))]
        if nx != x:
            walls[(min(x, nx), y, 'E')] = False
        else:
            walls[(x, min(y, ny), 'N')] = False
        seen.add((nx, ny))
        stack.append((nx, ny))
    closed = [k for k, v in walls.items() if v]
    for i in rng.choice(len(closed), int(loops * len(closed)), replace=False):
        walls[closed[i]] = False
    room_list = []
    for _ in range(rooms):
        rw, rh = rng.integers(2, 4), rng.integers(2, 4)
        x0, y0 = rng.integers(0, w - rw + 1), rng.integers(0, h - rh + 1)
        room_list.append((x0, y0, x0 + rw - 1, y0 + rh - 1))
        for x in range(x0, x0 + rw):
            for y in range(y0, y0 + rh):
                if x + 1 <= x0 + rw - 1:
                    walls[(x, y, 'E')] = False
                if y + 1 <= y0 + rh - 1:
                    walls[(x, y, 'N')] = False
    lay = Layout(w, h, walls, rooms=room_list)
    # rounded turns: a cell open on exactly two perpendicular sides gets an arc across its outer corner
    for x in range(w):
        for y in range(h):
            o = {d: lay.open(x, y, d) for d in "NSEW"}
            if sum(o.values()) != 2 or (o['N'] and o['S']) or (o['E'] and o['W']) or rng.random() > curve_p:
                continue
            ix = x + 1 if o['E'] else x                  # inner corner = between the two open sides
            iy = y + 1 if o['N'] else y
            a0 = {(1, 1): np.pi, (0, 1): 1.5 * np.pi, (1, 0): 0.5 * np.pi, (0, 0): 0.0}[(ix - x, iy - y)]
            lay.curves.append((ix * CELL, iy * CELL, 0.9 * CELL, a0, a0 + 0.5 * np.pi))
    return lay


def tmaze(arm=3, stem=3):
    """T-maze: home H at the bottom of the stem, cue C beside the stem, junction, arms A (left) and B (right).
    Cells: stem x = arm, y = 0 .. stem; arms along y = stem from x = 0 to 2 * arm."""
    w, h = 2 * arm + 1, stem + 1
    walls = _all_closed(w, h)
    for y in range(stem):
        walls[(arm, y, 'N')] = False
    for x in range(2 * arm):
        walls[(x, stem, 'E')] = False
    walls[(arm - 1, 0, 'E')] = False                     # cue alcove left of home
    lay = Layout(w, h, walls)
    lay.places = dict(H=(arm, 0), C=(arm - 1, 0), A=(0, stem), B=(2 * arm, stem), J=(arm, stem))
    return lay
