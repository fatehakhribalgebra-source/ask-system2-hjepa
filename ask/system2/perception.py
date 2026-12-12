# Copied from system2/perception.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Perception for the 8 Dec agents (run sheet 11 Dec, T5 / T5b; protocol 5.1): the only new piece of System 2.

It turns what the ant experiences, step by step, into the symbols the 8 Dec agents (`system2/friston_games/`) take:
  place    H / C / A / B (index 0..3 as in friston_games.walker.PLACES), None between places
  cue      0 none, 1 red, 2 amber   (tmaze.py's cue outcome index: 1 + context, with red <-> context 0 = food in A)
  reward   0 none, 1 food (eating), 2 no food (the grey ring)
  vis      0 none, 1 red, 2 green, 3 blue: the colour of the ball at the current place (colour game)
  feedback 0 none, 1 correct (eating), 2 incorrect (the grey ring)

TODAY (oracle labels): read from the env's info dict (place from xy, the rest from the info keys).
TOMORROW: the same interface reads k_sv / k_sig, the world model's latent labels (nearest codebook prototype).

A label counts only after it holds for `hold` consecutive L1 steps (2-step debounce; one L1 step = `l1_every` env
steps). Every change of a debounced reward / feedback from none to something is an outcome *event*; walkers wait for
a new event at the arms.
"""
from __future__ import annotations

PLACES = ("H", "C", "A", "B")


class Debounce:
    """A value is accepted once it has been seen in `hold` consecutive samples."""

    def __init__(self, hold=2, init=None):
        self.hold, self.value, self._cand, self._n = hold, init, init, 0

    def update(self, x):
        if x == self._cand:
            self._n += 1
        else:
            self._cand, self._n = x, 1
        if self._n >= self.hold and x != self.value:
            self.value = x
            return True
        return False


class OraclePerception:
    """Labels from env info (today). Feed it every env step with on_step(info)."""

    def __init__(self, l1_every=5, hold=2):
        self.l1_every, self.hold = l1_every, hold
        self.reset()

    def reset(self, info=None):
        self.t = 0
        self.place = Debounce(self.hold)
        self.cue = Debounce(self.hold, 0)
        self.reward = Debounce(self.hold, 0)
        self.vis = Debounce(self.hold, 0)
        self.reward_events = 0
        if info is not None:                  # the reset frame counts as a sample, and the agent starts at H
            self._sample(info)
            self.place.value = self.place._cand

    # -------------------------------------------------------------- raw (per-sample) labels from the env info
    @staticmethod
    def raw(info):
        p = PLACES[info["place"]] if info["place"] >= 0 else None
        cue = 1 + int(info["cue_id"]) if (p == "C" and info["cue_id"] >= 0) else 0
        rew = 1 if info["eating"] else (2 if info["no_food"] else 0)
        vis = 0
        if p in ("A", "C", "B") and info["ball_colours"][0] >= 0:
            arm = {"A": 0, "C": 1, "B": 2}[p]
            vis = 1 + int(info["ball_colours"][arm])
        return p, cue, rew, vis

    def _sample(self, info):
        p, cue, rew, vis = self.raw(info)
        self.place.update(p)
        self.cue.update(cue)
        if self.reward.update(rew) and rew != 0:
            self.reward_events += 1
        self.vis.update(vis)

    def on_step(self, info):
        self.t += 1
        if self.t % self.l1_every == 0:
            self._sample(info)

    # -------------------------------------------------------------- symbols for the agents
    @property
    def place_index(self):
        return None if self.place.value is None else PLACES.index(self.place.value)

    def tmaze_outcome(self):
        """(cue, reward) as tmaze.world_outcome returns them."""
        return (self.cue.value, self.reward.value)

    def tmaze2016_outcome(self):
        """The 2016 agent's single outcome: 0 centre; 1/2 left food / no food; 3/4 right food / no food;
        5/6 cue left / cue right."""
        p = self.place.value
        if p == "C":
            return 4 + self.cue.value
        if p in ("A", "B"):
            base = 1 if p == "A" else 3
            return base if self.reward.value == 1 else base + 1
        return 0

    def feedback(self):
        return self.reward.value          # eating -> correct (1), the ring -> incorrect (2)
