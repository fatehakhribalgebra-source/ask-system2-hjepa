# Copied from system2/hop_level.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Level 2 of the many-maze H-JEPA: one step = one hop to the next place (4 Dec 2026).

(latent here, side, level 1's dream of that hop) -> P(it goes somewhere), latent of the landing. Trained on the agent's own hops in the training mazes; the outcome
is read from the latent too (did the picture change by more than the border learned in places_check.py?), no positions or walls.
"""
import torch
from torch import nn


class HopLevel(nn.Module):
    def __init__(self, dz=384, width=1024, depth=3, drop=0.1, dream=True):
        super().__init__(); self.dream = dream; self.register_buffer("sc", torch.ones(1)); self.inp = nn.Linear(dz * (3 if dream else 1) + 4, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width)) for _ in range(depth)); self.norm = nn.LayerNorm(width); self.out, self.go = nn.Linear(width, dz), nn.Linear(width, 1)

    def forward(self, z, side, d):
        """z (n, 384), side (n,) int, d (n, 2, 384): level 1's dream after the push and after the whole hop -> logit, landing if it goes somewhere"""
        s = nn.functional.one_hot(side, 4).float(); x = [z / self.sc, s] + ([(d - z[:, None]).flatten(1) / self.sc] if self.dream else []); x = self.inp(torch.cat(x, -1))
        for f in self.blocks:
            x = x + f(x)
        x = self.norm(x); return self.go(x)[:, 0], z + self.sc * self.out(x)
