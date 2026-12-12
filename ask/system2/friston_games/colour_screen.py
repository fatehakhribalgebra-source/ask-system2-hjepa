# Copied from system2/friston_games/colour_screen.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""T-maze outcomes from a coloured screen instead of the game master (11 Dec).

On arrival the world shows its answer on the screen: the agent's whole view becomes one colour (or, in flash mode, a
short sequence of frames). System 2 does not get a symbol: it encodes what it sees with the frozen ant H-JEPA
(encoder -> z3) and the fast L3 head, and compares that latent with the latents it RECORDED of each screen beforehand
(exemplars, encoded at several ant poses). The nearest recorded screen is the outcome it observes.

  symbol   T-maze outcome (cue, reward)   screen
  none     (0, 0)                         no screen: the normal view (exemplars = the place frames)
  amber    (1, 0)  cue "food in A"        amber
  violet   (2, 0)  cue "food in B"        violet
  food     (0, 1)                         green
  nofood   (0, 2)                         grey

Flash mode (if two colours are confused): each symbol is a 4-frame sequence with its own on/off timing, compared
frame by frame (sum of distances).
"""
from __future__ import annotations

import numpy as np

SYMBOLS = ('none', 'amber', 'violet', 'food', 'nofood')
OUTCOME = {'none': (0, 0), 'amber': (1, 0), 'violet': (2, 0), 'food': (0, 1), 'nofood': (0, 2)}
SYMBOL_OF = {v: k for k, v in OUTCOME.items()}
RGB = {'amber': (255, 176, 0), 'violet': (140, 40, 220), 'food': (30, 200, 60), 'nofood': (128, 128, 128),
       'black': (0, 0, 0)}
# flash codes: 1 = the symbol's colour, 0 = black; None = the normal view
FLASH = {'none': [None] * 4, 'amber': [1, 0, 1, 0], 'violet': [1, 1, 0, 0], 'food': [1, 0, 0, 1], 'nofood': [1, 1, 1, 0]}


class ColourScreen:
    def __init__(self, walker, head=None, mode='static', space='fast'):
        """walker: AntWalker (its H-JEPA encoders and settled place frames); head: fast L3 head (torch module) or None;
        space: 'fast' (fast head on z3) or 'z3' (frozen z3)."""
        self.w, self.head, self.mode, self.space = walker, head, mode, space
        self.shape = np.asarray(walker.ex[0][0]['pixels']).shape
        self.ex = None

    # ------------------------------------------------------------------ what the world shows
    def frames(self, symbol, normal_px):
        """The frames on screen for `symbol` (normal_px = the view the ant has now)."""
        def frame(code):
            if code is None:
                return np.asarray(normal_px, np.uint8)
            c = RGB[symbol] if code == 1 else RGB['black']
            return np.broadcast_to(np.array(c, np.uint8), self.shape).copy()
        if self.mode == 'static':
            return [frame(None if symbol == 'none' else 1)]
        return [frame(c) for c in FLASH[symbol]]

    # ------------------------------------------------------------------ what System 2 makes of it
    def latent(self, px, info):
        z = self.w._encode(px, info)['embed_3'].reshape(-1).astype(np.float32)
        if self.space == 'z3' or self.head is None:
            return z
        t = self.w.torch
        p = next(self.head.parameters())
        with t.no_grad():
            return self.head(t.as_tensor(z, device=p.device, dtype=p.dtype)[None]).float().cpu().numpy()[0]

    def seq_latent(self, frames, info):
        return np.stack([self.latent(f, info) for f in frames])

    def record(self, infos):
        """Exemplars: every symbol's screen encoded at each pose in `infos` (settled frames with pixels, qpos, qvel)."""
        self.ex = {s: np.stack([self.seq_latent(self.frames(s, i['pixels']), i) for i in infos]) for s in SYMBOLS}
        return self.ex

    def read(self, frames, info):
        """Nearest recorded screen. Returns (symbol, distances per symbol)."""
        z = self.seq_latent(frames, info)
        d = {s: float(np.min(np.linalg.norm(e - z[None], axis=-1).sum(-1))) for s, e in self.ex.items()}
        return min(d, key=d.get), d

    @staticmethod
    def info_now(walker):
        e = walker.loco.env
        return dict(qpos=e.data.qpos.copy(), qvel=e.data.qvel.copy())
