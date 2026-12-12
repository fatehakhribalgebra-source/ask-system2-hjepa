# Copied from system2/play_vision.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""The 8 Dec T-maze agents on the ant, with outcomes from the perception module (run sheet 11 Dec T5, protocol 5.1).

Nothing in the agents changes: `tmaze.play_trial` and `tmaze2016.play_trial` (system2/friston_games/, unchanged
from antmaze-resnet-2026-12-09) are called as they are. Two things are swapped in, as the protocol says:
- the game master's outcome function (`tmaze.world_outcome`, `tmaze2016.outcome`) is replaced by one that reads the
  perception module's symbols (ask/system2/perception.py) from what the ant experiences in the env;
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

from ask.envs.tmaze.tmaze_env import CUES, PLACE_ARM, PLACE_IJ, ij_to_xy
from ask.system2.friston_games import tmaze, tmaze2016
from ask.system2.perception import PLACES, OraclePerception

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
            from ask.envs.tmaze.expert import walk_to_place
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


LOOK_BACK = 2.0            # colour game: look at a ball from this far in front of it (touching needs 1 m)


class ColourWorld(AntWorld):
    """The colour game (three_ball.py, T5b) on the ant. Each of the agent's time steps is an action u = (where w2,
    choice c2). The ant walks to look at w2's ball (from LOOK_BACK m) or to H; perception reads the ball's colour
    (`vis`). If c2 = colour X (1..3), the ant then walks to the ball the agent believes is X (argmax of the agent's
    belief over that ball's colour at decision time; ties go to the ball just looked at, then left/centre/right) and
    touches it; the env judges the touch (correct = that ball has the criterion ball's colour) and perception reads
    eating (correct) or the ring (incorrect) as the feedback. The walker reports the place of the look."""

    def new_trial(self, cols, seed):
        from ask.envs.tmaze.tmaze_env import COLOURS
        env = self.env
        env.absorb_terminate = False
        env.food_draw = None
        _, info = env.reset(seed=seed, options=dict(game="colour", ball_colours=tuple(COLOURS[c] for c in cols),
                                                    outcome="rule"))
        if self.expert is not None:
            self.expert.set_seed(seed)
        self.perc.reset(info)
        self.walks, self.seen, self.step_feedback = [], {}, 0
        self.last_u, self.last_q = None, None

    def wrap(self, agent):
        """Record the agent's action and its belief at decision time (the agent itself is untouched)."""
        act = agent.act

        def recorded_act(*a, **k):
            self.last_q = agent.qs.copy()
            u, G, p = act(*a, **k)
            self.last_u = int(u)
            return u, G, p
        return recorded_act

    def _goto_xy(self, xy, place):
        if self.walker_kind == "perfect":
            self.env.set_xy(np.asarray(xy, float))
            self.env.data.qvel[:] = 0.0
            mujoco.mj_forward(self.env.model, self.env.data)
            return dict(arrived_xy=True)
        from ask.envs.tmaze.expert import walk_to
        r = walk_to(self.env, self.expert, goal_xy=xy, sigma=self.sigma, max_steps=self.max_steps,
                    on_step=lambda ob, info: self.perc.on_step(info))
        return dict(arrived_xy=r["arrived"] and not r["flipped"], steps=r["steps"], flipped=r["flipped"])

    def walk(self, src, dst):
        from ask.envs.tmaze.tmaze_env import ARM_DIR, ARMS, ball_xy
        place = PLACES[dst]
        rec = dict(src=PLACES[src], dst=place, kind=self.walker_kind)
        self.step_feedback = 0
        # 1) look: H, or LOOK_BACK m in front of the ball at this place
        arm = PLACE_ARM.get(place)
        xy = ij_to_xy(PLACE_IJ["H"]) if arm is None else ball_xy(arm) - LOOK_BACK * np.array(ARM_DIR[arm])
        rec.update(self._goto_xy(xy, place))
        self._settle()
        got = self.perc.place_index
        rec["arrived"] = None if got is None else PLACES[got]
        if arm is not None and got == dst and self.perc.vis.value > 0:
            self.seen[ARMS.index(arm)] = self.perc.vis.value - 1
        # 2) choose: touch the ball the agent believes has colour X
        c2 = self.last_u % 4 if self.last_u is not None else 0
        if c2:
            q = self.last_q.reshape(3, 3, 3, 4, 4).sum((3, 4))
            marg = [q.sum((1, 2)), q.sum((0, 2)), q.sum((0, 1))]         # P(colour) of left, centre, right ball
            pb = np.array([m[c2 - 1] for m in marg])
            order = sorted(range(3), key=lambda b: (-round(float(pb[b]), 12), b != (ARMS.index(arm) if arm else -1), b))
            b = order[0]
            events0 = self.perc.reward_events
            r2 = self._goto_xy(ball_xy(ARMS[b]), place)
            seen = self._wait_outcome(events0, goal_xy=None if self.walker_kind == "perfect" else ball_xy(ARMS[b]))
            self.step_feedback = self.perc.reward.value if seen else 0
            for _ in range(MAX_WAIT):                                     # let the outcome end before moving on
                if self.perc.reward.value == 0:
                    break
                self._step(np.zeros(8))
            rec.update(touch=ARMS[b], touch_p=round(float(pb[b]), 4), feedback=int(self.step_feedback),
                       touch_arrived=r2["arrived_xy"])
        self.walks.append(rec)
        return src if got is None else got


class PerceivedCols:
    """Stands in for the ball colours inside three_ball.play_trial: ball k's colour as perception saw it this trial
    (-1 if not seen). play_trial uses it for `vis` at the place it looked at, which perception has just seen."""

    def __init__(self, world):
        self.world = world

    def __getitem__(self, k):
        return self.world.seen.get(int(k), -1)

    def __len__(self):
        return 3

    def __iter__(self):
        return iter(self[k] for k in range(3))


def play_trial_vision_colour(agent, world, cols, seed, **kw):
    """three_ball.play_trial, unchanged, with vis and feedback from perception and the ant as walker and chooser."""
    from ask.system2.friston_games import three_ball
    world.new_trial(cols, seed)
    act = agent.act
    agent.act = world.wrap(agent)
    try:
        with _swap(three_ball, "feedback_of", lambda rule, c, choice: 0 if choice == 0 else world.step_feedback):
            rec = three_ball.play_trial(agent, world, PerceivedCols(world), **kw)
    finally:
        agent.act = act
    rec["walks"] = world.walks
    rec["true_cols"] = list(map(int, cols))
    return rec


def play_trial_vision_2016(agent, world, ctx, world_rng, seed, **kw):
    """tmaze2016.play_trial, unchanged, with outcomes from perception and the ant as the walker."""
    world.new_trial(ctx, world_rng, seed)
    with _swap(tmaze2016, "outcome", _tmaze2016_outcome_from(world)):
        rec = tmaze2016.play_trial(agent, world, ctx, world_rng, **kw)
    rec["walks"] = world.walks
    return rec
