# Copied from system2/friston_games/walker.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""System 1 stand-ins for the Friston games: who walks the ant between the four places.

Places (both games): 0 = H (home, junction (3,4)), 1 = C (cue / centre ball, (3,2)), 2 = A (arm / left ball, (2,5)),
3 = B (arm / right ball, (5,4)). System 2 says "go to j"; the walker returns where the ant really is.
  PerfectWalker  - always arrives (run R0: the agents must match the papers).
  NoisyWalker(p) - fails with probability p (run R1); a failed walk leaves the ant where it started, and System 2 is
                   told the real place and decides again ("walk failed" arrow on the wiring drawing).
The H-JEPA walker (steps 3-5: goal image of j -> L3 -> L2 -> L1 in Visual AntMaze) plugs in with the same walk().
"""
from __future__ import annotations

import numpy as np

PLACES = ('H', 'C', 'A', 'B')


class PerfectWalker:
    name = 'perfect'

    def walk(self, src: int, dst: int) -> int:
        return dst


class NoisyWalker:
    def __init__(self, p: float, rng: np.random.Generator):
        self.p, self.rng = p, rng
        self.name = f'noisy{p:g}'

    def walk(self, src: int, dst: int) -> int:
        if src == dst:
            return dst
        return src if self.rng.random() < self.p else dst
