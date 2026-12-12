# Copied from experiments/pointmaze_ts/mazes.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Changed versions of PointMaze-medium for the generalisation tests (3 Dec 2026). Rows are x, columns are y.

The world model and the maps have only ever seen 'original'. Same size, start-up camera and physics in all of them.
Use: set_maze(name) BEFORE World() is created (one maze per process: one GL context).
"""
import os

ORIGINAL = ["########", "#OO##OO#", "#OO#OOO#", "##OOO###", "#OO#OOO#", "#O#OO#O#", "#OOO#OG#", "########"]


def _change(x, y, c):
    m = [list(r) for r in ORIGINAL]
    assert m[x][y] != c
    m[x][y] = c
    return ["".join(r) for r in m]


MAZES = {
    "original": ORIGINAL,
    "closed": _change(3, 3, "#"),        # the central corridor is walled up; everything stays reachable the long way round
    "shortcut": _change(5, 5, "O"),      # one wall block removed: a new short way between two corridors
    "new": ["########", "#OOOOOG#", "#O#O##O#", "#OOOO#O#", "###OO###", "#OOOOOO#", "#OO##OO#", "########"],  # d4rl medium-eval
}
CHANGED_CELL = {"closed": (3, 3), "shortcut": (5, 5)}


def spec(name):
    return "\\".join(MAZES[name])


def set_maze(name):
    if name != "original":
        os.environ["TS_MAZE_MEDIUM"] = spec(name)
