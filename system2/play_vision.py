"""The 8 Dec T-maze agents on the ant, with outcomes from the perception module (run sheet 11 Dec T5, protocol 5.1).

Nothing in the agents changes: `tmaze.play_trial` and `tmaze2016.play_trial` (system2/friston_games/, unchanged
from antmaze-resnet-2026-12-09) are called as they are. Two things are swapped in, as the protocol says:
- the game master's outcome function (`tmaze.world_outcome`, `tmaze2016.outcome`) is replaced by one that reads the
  perception module's symbols (system2/perception.py) from what the ant experiences in the env;
- the walker is the ant: `walk(src, dst)` moves it (scripted perfect walker, or the OGBench expert) and returns
  where perception says it arrived.

The world stays the world: each trial the env shows the cue of the trial's context at C (red <-> context 0 = food in
A, amber <-> context 1); when the ant enters an arm, the env takes the same draw from the same `world_rng` as the
8 Dec game master (`rng.random() < p if baited else 1 - p`), at the same moment (arrival), and shows food or the grey
ring; perception reads eating / the ring. So with correct labels and a walker that always arrives, D (game master)
and V (perception) must be bit-identical (gate G5).
"""
from __future__ import annotations

import contextlib

import mujoco
import numpy as np

from envs.tmaze.tmaze_env import CUES, PLACE_ARM, PLACE_IJ, ij_to_xy
from system2.friston_games import tmaze, tmaze2016
from system2.perception import PLACES, OraclePerception

P_REWARD = 0.98
SETTLE_STEPS = 10          # env steps (2 L1 steps) to settle and look after arriving / staying
MAX_WAIT = 120             # env steps to wait for an outcome at an arm


class AntWorld:
    """The env + perception for one trial at a time. `walker_kind`: 'perfect' (scripted: teleport to the place,
    stand still) or 'expert' (the OGBench expert walks there with oracle BFS directions)."""

    def __init__(self, env, perception=None, walker_kind="perfect", expert=None, sigma=0.2, max_steps=300):
        self.env, self.walker_kind, self.expert, self.sigma, self.max_steps = env, walker_kind, expert, sigma, max_steps
        self.perc = perception or OraclePerception()
        self.name = f"ant-{walker_kind}"
        self.world_rng = None
        self.ctx = None
        self.walks = []                         # details of every walk this trial (failures, steps, flips)

    # ---------------------------------------------------------------- world: one trial
    def new_trial(self, ctx, world_rng, seed):
        self.ctx, self.world_rng, self.walks = ctx, world_rng, []
        env = self.env
        env.absorb_terminate = False            # stays in an arm are allowed (2016 agent); outcomes repeat there
        env.food_draw = self._food_draw
        _, info = env.reset(seed=seed, options=dict(game="tmaze", cue=CUES[ctx], context="AB"[ctx],
                                                    food_shown=False))
        if self.expert is not None:
            self.expert.set_seed(seed)
        self.perc.reset(info)

    def _food_draw(self, arm):
        """The 8 Dec game master's reward draw, verbatim, made by the world when the ant enters an arm."""
        place = {"left": tmaze.A, "right": tmaze.B}[arm]
        baited = (place == tmaze.A) == (self.ctx == 0)
        return bool(self.world_rng.random() < (P_REWARD if baited else 1 - P_REWARD))

    # ---------------------------------------------------------------- stepping
    def _step(self, action):
        _, _, term, _, info = self.env.step(action)
        self.perc.on_step(info)
        return term

    def _teleport(self, place):
        xy = ij_to_xy(PLACE_IJ[place])
        self.env.set_xy(np.asarray(xy, float))
        self.env.data.qvel[:] = 0.0
        mujoco.mj_forward(self.env.model, self.env.data)

    def _wait_outcome(self, events0, goal_xy=None):
        """Stand (perfect) or keep walking onto the goal (expert) until perception reports a new outcome event."""
        for _ in range(MAX_WAIT):
            if self.perc.reward_events > events0:
                return True
            a = np.zeros(8) if goal_xy is None else self.expert.act(self.env, goal_xy, self.sigma)
            self._step(a)
        return self.perc.reward_events > events0

    def _settle(self):
        for _ in range(SETTLE_STEPS):
            self._step(np.zeros(8))

    # ---------------------------------------------------------------- the walker interface of the 8 Dec agents
    def walk(self, src, dst):
        place = PLACES[dst]
        is_arm = place in ("A", "B")
        events0 = self.perc.reward_events
        rec = dict(src=PLACES[src], dst=place, kind=self.walker_kind)
        if src == dst:                                              # a stay: one more time step here
            if is_arm:
                for _ in range(MAX_WAIT):                           # let the last outcome end (label back to none)
                    if self.perc.reward.value == 0:
                        break
                    self._step(np.zeros(8))
                events0 = self.perc.reward_events
                self.env.repeat_outcome()
                rec["outcome_seen"] = self._wait_outcome(events0)
            else:
                self._settle()
        elif self.walker_kind == "perfect":
            self._teleport(place)
            if is_arm:
                rec["outcome_seen"] = self._wait_outcome(events0)
            else:
                self._settle()
        else:
            from envs.tmaze.expert import walk_to_place
            r = walk_to_place(self.env, self.expert, place, sigma=self.sigma, max_steps=self.max_steps,
                              on_step=lambda ob, info: self.perc.on_step(info))
            rec.update(steps=r["steps"], arrived_xy=r["arrived"], flipped=r["flipped"])
            if r["arrived"] and not r["flipped"]:
                if is_arm:
                    rec["outcome_seen"] = self._wait_outcome(events0, goal_xy=ij_to_xy(PLACE_IJ[place]))
                else:
                    self._settle()
        got = self.perc.place_index
        rec["arrived"] = None if got is None else PLACES[got]
        self.walks.append(rec)
        return src if got is None else got


# -------------------------------------------------------------------- outcome functions read from perception
def _tmaze_outcome_from(world):
    def outcome(place, ctx, rng, p_reward=0.98):              # same signature as tmaze.world_outcome
        return world.perc.tmaze_outcome()
    return outcome


def _tmaze2016_outcome_from(world):
    def outcome(loc, ctx, rng, p=0.98):                        # same signature as tmaze2016.outcome
        return world.perc.tmaze2016_outcome()
    return outcome


@contextlib.contextmanager
def _swap(module, name, fn):
    old = getattr(module, name)
    setattr(module, name, fn)
    try:
        yield
    finally:
        setattr(module, name, old)


def play_trial_vision(agent, world, ctx, world_rng, seed, **kw):
    """tmaze.play_trial, unchanged, with outcomes from perception and the ant as the walker."""
    world.new_trial(ctx, world_rng, seed)
    with _swap(tmaze, "world_outcome", _tmaze_outcome_from(world)):
        rec = tmaze.play_trial(agent, world, ctx, world_rng, **kw)
    rec["walks"] = world.walks
    return rec


def play_trial_vision_2016(agent, world, ctx, world_rng, seed, **kw):
    """tmaze2016.play_trial, unchanged, with outcomes from perception and the ant as the walker."""
    world.new_trial(ctx, world_rng, seed)
    with _swap(tmaze2016, "outcome", _tmaze2016_outcome_from(world)):
        rec = tmaze2016.play_trial(agent, world, ctx, world_rng, **kw)
    rec["walks"] = world.walks
    return rec
