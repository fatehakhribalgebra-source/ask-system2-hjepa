# Copied from system2/friston_games/route_walker.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Two System 2s over the ant (11 Dec): the Friston agent chooses the PLACE (H, C, A, B), a route System 2 gives
H-JEPA the CHECKPOINTS on the way, one after the other (as the PointMaze place graph handed MPC-GD the next place).

The route System 2 holds the maze as a graph of cells (antmaze-medium, 8 x 8; free cells joined to their free
neighbours) and plans the shortest path between the two places' cells. Every cell on the way becomes a checkpoint
with its own exemplar goal images (settled frames of the ant at the cell centre, as the four places have). A walk
"go to A" from H is then H -> cell (2,4) -> A: H-JEPA is aimed at the next checkpoint until it is within `tol`, then
at the following one. The graph is the known maze layout (oracle), not learned from walks yet.

    w = RouteWalker(seed=42, ...)          # same arguments as AntWalker
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .ant_walker import PLACE_IJ, AntWalker

MEDIUM = [[1, 1, 1, 1, 1, 1, 1, 1], [1, 0, 0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 0, 0, 0, 1], [1, 1, 0, 0, 0, 1, 1, 1],
          [1, 0, 0, 1, 0, 0, 0, 1], [1, 0, 1, 0, 0, 1, 0, 1], [1, 0, 0, 0, 1, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1]]


def cell_path(a, b, maze=MEDIUM):
    """Shortest 4-connected path of free cells from a to b (both included)."""
    prev, q = {a: None}, deque([a])
    while q:
        c = q.popleft()
        if c == b:
            break
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + di, c[1] + dj)
            if n not in prev and not maze[n[0]][n[1]]:
                prev[n] = c; q.append(n)
    path, c = [], b
    while c is not None:
        path.append(c); c = prev[c]
    return path[::-1]


class RouteWalker(AntWalker):
    def __init__(self, *args, n_cell_exemplars=3, **kw):
        kw['checkpoints'] = True
        super().__init__(*args, **kw)
        self.name += '_cells'
        self.n_cell_ex = n_cell_exemplars
        self.cell_of = {v: k for k, v in PLACE_IJ.items()}
        for a in PLACE_IJ.values():                                   # exemplars of every cell between two places,
            for b in PLACE_IJ.values():                               # made once before the game (the ant is placed
                for c in cell_path(a, b)[1:-1]:                       # afterwards with place_at)
                    self._cell(c)

    def _cell(self, ij):
        """Checkpoint key of a cell: the place index if the cell is a place, else the cell itself (exemplars made once)."""
        if ij in self.cell_of:
            return self.cell_of[ij]
        if ij not in self.xy:
            self.xy[ij] = np.asarray(self.loco.env.ij_to_xy(ij), float)
            self.ex[ij] = [self.loco.settled_info_from_xy(self.xy[ij], render_pixels=True) for _ in range(self.n_cell_ex)]
        return ij

    def route(self, src, dst):
        if src == dst:
            return [dst]
        return [self._cell(c) for c in cell_path(PLACE_IJ[src], PLACE_IJ[dst])[1:]]
