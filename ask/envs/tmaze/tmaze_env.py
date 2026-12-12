# Copied from envs/tmaze/tmaze_env.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Three-arm ("psi") maze for the OGBench ant: the T-maze game and the colour game in one env.

Protocol: docs/protocol/PROTOCOL_FINAL_cue_food_tmaze.md (11 Dec), section 2. Run sheet 11 Dec, T1.

    env = make_tmaze_env(size=64)                       # 64 for H-JEPA, 224 for DINO (later)
    ob, info = env.reset(seed=3, options=dict(game='tmaze', cue='red', context='A'))
    ob, info = env.reset(seed=4, options=dict(game='colour', ball_colours=('red', 'green', 'blue'), outcome='rule'))
    ob, r, terminated, truncated, info = env.step(action)   # info['action'] = the action actually applied

Layout (x = 4j - 4, y = 4i - 4; the ant walks toward +y, the 'wide' camera looks toward +y, so -x is screen-left),
mapped onto Friston's four places:

    H = junction (4,3)        default start; "stay"
    C = centre-arm end (6,3)  T-maze: the cue (red disc or amber box);   colour game: centre ball
    A = left-arm end (4,1)    T-maze: food or no food, absorbing;        colour game: left ball
    B = right-arm end (4,5)   T-maze: food or no food, absorbing;        colour game: right ball
    stem bottom (1,3)         extra start cell, training data only

T-maze game: the baited arm (`context`) shows white food with p = 0.98 (as in the papers), the other arm none.
Entering A or B (torso within 1.0 m of the arm end for 2 L1 steps = 10 env steps) absorbs: the ant eats for 40 env
steps if the food shows there, else the grey ring shows for 20 env steps; then the episode ends. C and H are not
absorbing. Colour game: touching a ball (within 1.0 m for 2 L1 steps) gives food + eating if correct, else the ring;
then the episode ends.

Everything added (cues, food, balls, the "wrong" ring) is visual only (contype = conaffinity = 0): the physics, and
so the walking expert, are those of the plain OGBench ant. Episode length limits belong to the caller.

Design choices not fixed by the protocol (also listed in the prep report):
- While the "wrong" ring shows (20 env steps), the action is zeroed as during eating, so "wrong" is a still state.
- Reset is fully seeded: OGBench's position noise uses the global np.random and its warm-up actions use the action
  space's own RNG; both are replaced by generators seeded from `seed`.
"""
import colorsys
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from gymnasium.spaces import Box

if os.name != "nt":
    os.environ.setdefault("MUJOCO_GL", "egl")

from ogbench.locomaze.maze import make_maze_env  # noqa: E402

PMAP = [[1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 1, 1, 1],
        [1, 1, 1, 0, 1, 1, 1],
        [1, 1, 1, 0, 1, 1, 1],
        [1, 0, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 1, 1, 1],
        [1, 1, 1, 0, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1]]
UNIT = 4.0
JUNCTION_IJ = (4, 3)                               # H
START_IJ = JUNCTION_IJ                             # default start = H
STEM_BOTTOM_IJ = (1, 3)                            # extra start cell (training data only)
STEM_MID_IJ = (2, 3)

ARMS = ("left", "centre", "right")                 # index order used everywhere (ball order too)
ARM_END_IJ = {"left": (4, 1), "centre": (6, 3), "right": (4, 5)}
ARM_DIR = {"left": (-1.0, 0.0), "centre": (0.0, 1.0), "right": (1.0, 0.0)}   # outward direction at the arm end

PLACES = ("H", "C", "A", "B")                      # info['place'] = index here, -1 = none
PLACE_IJ = {"H": JUNCTION_IJ, "C": ARM_END_IJ["centre"], "A": ARM_END_IJ["left"], "B": ARM_END_IJ["right"]}
PLACE_ARM = {"A": "left", "C": "centre", "B": "right"}
ARM_PLACE = {v: k for k, v in PLACE_ARM.items()}

CUES = ("red", "amber")
COLOURS = ("red", "green", "blue")
COLOUR_RGBA = {"red": ".9 .1 .1 1", "green": ".1 .75 .1 1", "blue": ".1 .3 .95 1"}

CUE_BEYOND = 1.0         # m past the C cell centre (as the centre ball)
FOOD_RADIUS = 1.0
FOOD_P = 0.98            # the baited arm shows food with this probability (as in the papers)
ENTER_DIST = 1.0         # torso within this of an arm end (T-maze) or a ball (colour game) ...
ENTER_STEPS = 10         # ... for 2 L1 steps (= 10 env steps) enters the arm / touches the ball
EAT_DIST = ENTER_DIST    # kept for older imports
EAT_STEPS = 40           # env steps (4 s)
BALL_RADIUS = 0.6
BALL_BEYOND = 1.0        # m beyond the arm-end cell centre
CHOOSE_DIST = ENTER_DIST
CHOOSE_STEPS = ENTER_STEPS
WRONG_STEPS = 20         # env steps the grey "no food" ring shows
RING_RADIUS = 1.1
RING_SEGMENTS = 16


def ij_to_xy(ij):
    return np.array([ij[1] * UNIT - 4.0, ij[0] * UNIT - 4.0])


def xy_to_ij(xy):
    return int(np.floor((xy[1] + 4.0) / UNIT + 0.5)), int(np.floor((xy[0] + 4.0) / UNIT + 0.5))


def place_of(xy):
    """'H', 'C', 'A', 'B' when the torso is in that place's cell, else None."""
    ij = xy_to_ij(xy)
    for p, pij in PLACE_IJ.items():
        if ij == tuple(pij):
            return p
    return None


def _arm(x):
    """Accept 'A'/'B'/'C' or 'left'/'centre'/'right'; None/'none' -> None."""
    if x in (None, "none"):
        return None
    return PLACE_ARM.get(x, x)


def ball_xy(arm):
    return ij_to_xy(ARM_END_IJ[arm]) + BALL_BEYOND * np.array(ARM_DIR[arm])


def rule_correct_arm(ball_colours):
    """The true rule (paper's rule 65): the centre ball is the context; red -> left, green -> centre, blue -> right."""
    return ARMS[COLOURS.index(ball_colours[1])]


_CLASS_CACHE = {}


def _base_class():
    if "base" not in _CLASS_CACHE:
        probe = make_maze_env("ant", "maze", maze_type="arena", ob_type="states")
        _CLASS_CACHE["base"] = type(probe)
        probe.close()
    return _CLASS_CACHE["base"]


LAYOUTS = ("tmaze", "medium")    # info['layout'] index; 'medium' = OGBench antmaze-medium (the H-JEPA paper's maze)
OBJ_SLOTS = ("cue", "spot_left", "spot_right", "ball_left", "ball_centre", "ball_right")   # info['obj_xy'] rows
OBJ_JITTER = 1.0                 # random_objects: offset (m, each axis) of an object from its cell centre


def make_tmaze_env(size=64, camera_name="wide", ob_type="pixels", layout="tmaze"):
    """The env at `size` x `size` px (64 for H-JEPA, 224 for DINO). layout 'tmaze' (the three-arm maze) or 'medium'
    (OGBench antmaze-medium). The fixed places of the T-maze only exist in 'tmaze'; in 'medium' use
    reset(options=dict(random_objects=True, init_ij=...))."""
    assert layout in LAYOUTS
    cls = _CLASS_CACHE.get("tmaze")
    if cls is None:
        cls = _CLASS_CACHE["tmaze"] = type("TMazeEnv", (_TMazeMixin, _base_class()), {})
    return cls(maze_type="arena" if layout == "tmaze" else layout, ob_type=ob_type, width=size, height=size,
               camera_name=camera_name, terminate_at_goal=False)


class _TMazeMixin:
    # ------------------------------------------------------------------------------------------------ build
    def update_tree(self, tree):
        self.layout = "tmaze" if self._maze_type == "arena" else self._maze_type
        if self.layout == "tmaze":
            self.maze_map = np.array(PMAP)
        super().update_tree(tree)
        wb = tree.find(".//worldbody")
        torso = tree.find('.//body[@name="torso"]')
        ET.SubElement(torso, "camera", name="wide", pos="0 -5 10", xyaxes="1 0 0 0 2 1", mode="trackcom")

        def vis(parent, **kw):
            return ET.SubElement(parent, "geom", contype="0", conaffinity="0", **kw)

        # The cue lies at C (end of the centre arm), CUE_BEYOND m past the cell centre like the centre ball: at the
        # cell centre its far edge showed at the top of the view from H (T1 view sheet, 11 Dec).
        cx, cy = ij_to_xy(PLACE_IJ["C"]) + CUE_BEYOND * np.array(ARM_DIR["centre"])
        vis(wb, name="cue_red", type="cylinder", size="1.0 .02", pos=f"{cx} {cy} .02", rgba=".9 .1 .1 0")
        vis(wb, name="cue_amber", type="box", size=".7 .7 .02", pos=f"{cx} {cy} .02", rgba="1 .65 0 0")
        for arm in ARMS:
            x, y = ij_to_xy(ARM_END_IJ[arm])
            vis(wb, name=f"food_{arm}", type="cylinder", size=f"{FOOD_RADIUS} .03", pos=f"{x} {y} .03", rgba="1 1 1 0")
            bx, by = ball_xy(arm)
            for c in COLOURS:
                rgba = COLOUR_RGBA[c][:-1] + "0"
                vis(wb, name=f"ball_{arm}_{c}", type="sphere", size=f"{BALL_RADIUS}", pos=f"{bx} {by} {BALL_RADIUS}",
                    rgba=rgba)
        ring = ET.SubElement(wb, "body", name="wrong_ring", mocap="true", pos="0 0 -5")
        for k in range(RING_SEGMENTS):
            a0, a1 = 2 * np.pi * k / RING_SEGMENTS, 2 * np.pi * (k + 0.8) / RING_SEGMENTS
            p0 = RING_RADIUS * np.array([np.cos(a0), np.sin(a0)])
            p1 = RING_RADIUS * np.array([np.cos(a1), np.sin(a1)])
            vis(ring, type="capsule", size=".13", rgba=".3 .3 .3 1",
                fromto=f"{p0[0]:.3f} {p0[1]:.3f} .05 {p1[0]:.3f} {p1[1]:.3f} .05")

    def set_tasks(self):
        # Only valid cells: the arena's built-in task can start the ant inside a wall of this map.
        self.task_infos = [dict(task_name=f"task{k + 1}", init_ij=START_IJ, init_xy=ij_to_xy(START_IJ),
                                goal_ij=PLACE_IJ[p], goal_xy=ij_to_xy(PLACE_IJ[p])) for k, p in enumerate("CAB")]
        self._rng = np.random.default_rng(0)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._ob_type == "pixels":
            self.observation_space = Box(0, 255, (self.height, self.width, 3), np.uint8)
        m = self.model
        gid = lambda n: m.geom(n).id
        self._g_cue = {c: gid(f"cue_{c}") for c in CUES}
        self._g_food = {a: gid(f"food_{a}") for a in ARMS}
        self._g_ball = {(a, c): gid(f"ball_{a}_{c}") for a in ARMS for c in COLOURS}
        self._ring_mocap = m.body_mocapid[m.body("wrong_ring").id]
        self._light = m.light("global").id
        self._base_light_diffuse = m.light_diffuse[self._light].copy()
        self._base_food_size = m.geom_size[self._g_food["left"]].copy()
        self._init_noise_pending = False
        self.food_draw = None          # optional world draw at arm entry (see _enter)
        self.absorb_terminate = True   # False: an outcome in A/B does not end the episode (see repeat_outcome)
        self._base_geom_pos = m.geom_pos.copy()
        self._new_episode_state(game="none")
        self._fixed_objects()

    # ------------------------------------------------------------------------------------------------ helpers
    def add_noise(self, xy):  # OGBench's version uses the global np.random; this one is seeded per episode
        r = self._rng.uniform(-self._noise, self._noise, size=2) * self._maze_unit / 4
        if self._init_noise_pending and not self.random_objects:   # fixed layout, start position: never shift it
            r[1] = -abs(r[1])                 # toward C (from 1 m into the centre arm the cue's edge shows; T1 check)
            self._init_noise_pending = False
        return xy[0] + r[0], xy[1] + r[1]

    def _alpha(self, g, a):
        self.model.geom_rgba[g, 3] = a

    # ------------------------------------------------------------------------------------------------ object layout
    def _fixed_objects(self):
        """The T-maze's fixed layout (protocol 11 Dec): cue at C, food at the arm ends A/B, balls past the arm ends."""
        self.model.geom_pos[:] = self._base_geom_pos
        self.random_objects = False
        self.cue_xy = ij_to_xy(PLACE_IJ["C"]) + CUE_BEYOND * np.array(ARM_DIR["centre"])
        self.spot_xy = {a: ij_to_xy(ARM_END_IJ[a]) for a in ARMS}          # food spots (left = A, right = B)
        self.ball_pos = {a: ball_xy(a) for a in ARMS}
        self.place_ij = dict(PLACE_IJ) if self.layout == "tmaze" else {}

    def _random_objects(self, init_ij):
        """Every object in its own random free cell (never the start cell), offset up to OBJ_JITTER m from the cell
        centre in x and y. Places follow the objects: C = the cue's cell, A/B = the food spots' cells (also the left /
        right balls' cells in the colour game), H = the start cell."""
        free = [tuple(int(v) for v in c) for c in np.argwhere(self.maze_map == 0) if tuple(c) != tuple(init_ij)]
        cells = [free[k] for k in self._rng.permutation(len(free))[:6]]
        jit = self._rng.uniform(-OBJ_JITTER, OBJ_JITTER, size=(6, 2))
        xy = [ij_to_xy(c) + j for c, j in zip(cells, jit)]
        self.model.geom_pos[:] = self._base_geom_pos
        self.random_objects = True
        self.cue_xy = xy[0]
        self.spot_xy = {"left": xy[1], "right": xy[2], "centre": xy[0]}
        self.ball_pos = {"left": xy[3], "centre": xy[4], "right": xy[5]}
        if self.game == "colour":                      # A/B/C = the balls' cells
            self.place_ij = {"H": tuple(init_ij), "C": cells[4], "A": cells[3], "B": cells[5]}
        else:
            self.place_ij = {"H": tuple(init_ij), "C": cells[0], "A": cells[1], "B": cells[2]}
        m = self.model
        for g in self._g_cue.values():
            m.geom_pos[g, :2] = self.cue_xy
        for a, g in self._g_food.items():
            m.geom_pos[g, :2] = self.spot_xy[a]
        for (a, _), g in self._g_ball.items():
            m.geom_pos[g, :2] = self.ball_pos[a]

    def _place_of(self, xy):
        ij = self.xy_to_ij(xy)
        for p in PLACES:                               # H first: with random objects H may share no cell with others
            if self.place_ij.get(p) == ij:
                return p
        return None

    def obj_xy(self):
        """(6, 2) positions of OBJ_SLOTS this episode; NaN for objects the current game does not show."""
        out = np.full((6, 2), np.nan, np.float32)
        if self.game == "tmaze":
            out[0], out[1], out[2] = self.cue_xy, self.spot_xy["left"], self.spot_xy["right"]
        elif self.game == "colour":
            out[3], out[4], out[5] = self.ball_pos["left"], self.ball_pos["centre"], self.ball_pos["right"]
        return out

    def _new_episode_state(self, game):
        self.game = game
        self.cue = None
        self.context = None                          # T-maze: the baited arm
        self.food_arm = None                         # T-maze: the arm where food actually shows (p = 0.98), or None
        self.ball_colours = None
        self.outcome_mode = None
        self.eating, self.eat_t = False, 0
        self.wrong, self.wrong_t = False, 0
        self.chosen_ball, self.outcome = None, None
        self.near_count = {a: 0 for a in ARMS}
        self.entered_arm = None
        self.terminated = False

    def _restore_look(self):
        m = self.model
        for g in list(self._g_cue.values()) + list(self._g_food.values()) + list(self._g_ball.values()):
            self._alpha(g, 0.0)
        for g in self._g_food.values():
            m.geom_size[g] = self._base_food_size
            m.geom_rgba[g, :3] = 1.0
        m.light_diffuse[self._light] = self._base_light_diffuse
        self.data.mocap_pos[self._ring_mocap] = [0, 0, -5]

    def _show_food(self, arm):
        self._alpha(self._g_food[arm], 1.0)

    def _celebrate(self):
        """Food hue cycles, radius pulses 1.0 -> 1.3, the global light flashes colour (as ask/envs/mouse/world.py)."""
        t, m = self.eat_t, self.model
        g = self._g_food[self._eat_arm]
        hue = (t * 0.11) % 1.0
        pulse = 0.5 + 0.5 * np.sin(t * 0.9)
        m.geom_rgba[g, :3] = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        m.geom_size[g, 0] = FOOD_RADIUS * (1.0 + 0.3 * pulse)
        r, gg, b = colorsys.hsv_to_rgb((hue + 0.5) % 1.0, 0.8, 1.0)
        m.light_diffuse[self._light] = np.array([r, gg, b]) * (0.6 + 0.6 * pulse)

    def _start_eating(self, arm):
        self.eating, self.eat_t, self._eat_arm = True, 0, arm
        self._show_food(arm)
        self._celebrate()

    # ------------------------------------------------------------------------------------------------ API
    def reset(self, seed=None, options=None):
        """options (task_info is always passed to OGBench's reset):
        - game='tmaze': cue in CUES (random if absent); context = the baited arm, 'A'/'B' (or 'left'/'right'; random
          if absent). Food shows there with p = FOOD_P; `food_shown` (True/False) overrides the draw.
          Legacy: food_arm='left'/'right'/'none' sets the shown arm directly (context = it, or random if 'none').
        - game='colour': ball_colours (3 names in COLOURS, order left/centre/right; random if absent),
          outcome in {'rule', 'random'}.
        Optional init_ij (default H) / goal_ij."""
        o = dict(options or {})
        game = o.get("game", "tmaze")
        self._rng = np.random.default_rng(seed)
        self.action_space.seed(None if seed is None else int(seed))
        self._new_episode_state(game)
        self._restore_look()
        init_ij = tuple(o.get("init_ij", START_IJ))
        if o.get("random_objects", self.layout != "tmaze"):
            # drawn from a separate stream so the game draws below stay those of the fixed layout for the same seed
            rng, self._rng = self._rng, np.random.default_rng([0 if seed is None else int(seed), 11])
            self._random_objects(init_ij)
            self._rng = rng
        else:
            self._fixed_objects()
        if game == "tmaze":
            self.cue = o.get("cue") or CUES[self._rng.integers(2)]
            if "food_arm" in o and "context" not in o:           # legacy call
                fa = _arm(o["food_arm"])
                self.context = fa or ("left", "right")[self._rng.integers(2)]
                self.food_arm = fa
            else:
                ctx = _arm(o.get("context")) or ("left", "right")[self._rng.integers(2)]
                shown = o.get("food_shown")
                if shown is None:
                    shown = bool(self._rng.random() < FOOD_P)
                self.context = ctx
                self.food_arm = ctx if shown else None
            assert self.cue in CUES and self.context in ("left", "right") and self.food_arm in (None, "left", "right")
            self._alpha(self._g_cue[self.cue], 1.0)
            if self.food_arm is not None:
                self._show_food(self.food_arm)
            goal_ij = self.xy_to_ij(self.cue_xy)
        elif game == "colour":
            bc = o.get("ball_colours")
            if bc is None:
                bc = tuple(COLOURS[k] for k in self._rng.integers(3, size=3))
            self.ball_colours = tuple(bc)
            self.outcome_mode = o.get("outcome", "random")
            assert len(self.ball_colours) == 3 and all(c in COLOURS for c in self.ball_colours)
            assert self.outcome_mode in ("rule", "random")
            for arm, c in zip(ARMS, self.ball_colours):
                self._alpha(self._g_ball[(arm, c)], 1.0)
            goal_ij = init_ij
        else:
            raise ValueError(f"unknown game {game!r}")
        task_info = dict(init_ij=init_ij, goal_ij=o.get("goal_ij", goal_ij))
        self._init_noise_pending = True
        ob, info = super().reset(seed=seed, options=dict(task_info=task_info))
        self._init_noise_pending = False
        mujoco.mj_forward(self.model, self.data)
        ob = self.get_ob()
        info.update(self._info(np.zeros(self.action_space.shape)))
        info["seed"] = -1 if seed is None else int(seed)
        return ob, info

    def step(self, action):
        assert not self.terminated, "episode is over: call reset()"
        action = np.asarray(action, dtype=np.float64)
        if self.eating or self.wrong:
            action = np.zeros_like(action)          # the ant stands; this zero is what is returned and stored
        ob, reward, _, truncated, info = super().step(action)
        xy = self.get_xy()
        changed = False

        if self.eating:
            self.eat_t += 1
            if self.eat_t >= EAT_STEPS:                 # food eaten: hide it, restore the normal look
                g = self._g_food[self._eat_arm]
                self._alpha(g, 0.0)
                self.model.geom_size[g] = self._base_food_size
                self.model.geom_rgba[g, :3] = 1.0
                self.model.light_diffuse[self._light] = self._base_light_diffuse
                self._outcome_over()
            else:
                self._celebrate()
            changed = True
        elif self.wrong:
            self.wrong_t += 1
            self.data.mocap_pos[self._ring_mocap] = [xy[0], xy[1], 0.0]
            if self.wrong_t >= WRONG_STEPS:
                self.data.mocap_pos[self._ring_mocap] = [0, 0, -5]
                self._outcome_over()
            changed = True
        elif self.game == "tmaze" and self.outcome is None:   # A and B are absorbing
            for arm in ("left", "right"):
                near = np.linalg.norm(xy - self.spot_xy[arm]) < ENTER_DIST
                self.near_count[arm] = self.near_count[arm] + 1 if near else 0
                if self.near_count[arm] >= ENTER_STEPS:
                    self._enter(arm, xy)
                    changed = True
                    break
        elif self.game == "colour" and self.outcome is None:
            for arm in ARMS:
                near = np.linalg.norm(xy - self.ball_pos[arm]) < CHOOSE_DIST
                self.near_count[arm] = self.near_count[arm] + 1 if near else 0
                if self.near_count[arm] >= CHOOSE_STEPS:
                    self._choose(arm, xy)
                    changed = True
                    break

        if changed and self._ob_type == "pixels":
            mujoco.mj_forward(self.model, self.data)
            ob = self.get_ob()
        info.update(self._info(action))
        return ob, 0.0, self.terminated, truncated, info

    def _enter(self, arm, xy):
        """T-maze: the ant entered arm A or B. Food there -> eating; else the grey ring. Either way the episode ends
        (unless absorb_terminate is False: then the ant stays in the arm and the outcome can show again, see
        repeat_outcome()).

        If `self.food_draw` is set (a callable arm -> bool, e.g. the 8 Dec game's world draw with its own rng), it
        decides at this moment whether food shows in the entered arm, instead of the draw made at reset."""
        self.chosen_ball = arm                       # the arm entered (T-maze) or the ball touched (colour game)
        self.entered_arm = arm
        if self.food_draw is not None:
            for a in ("left", "right"):
                self._alpha(self._g_food[a], 0.0)
            self.food_arm = arm if self.food_draw(arm) else None
            if self.food_arm is not None:
                self._show_food(arm)
        if self.food_arm == arm:
            self.outcome = "correct"
            self._start_eating(arm)
        else:
            self.outcome = "wrong"
            self.wrong, self.wrong_t = True, 0
            self.data.mocap_pos[self._ring_mocap] = [xy[0], xy[1], 0.0]

    def _outcome_over(self):
        if not self.absorb_terminate:
            # the episode goes on: T-maze, the ant stays in the arm and repeat_outcome() shows the outcome again;
            # colour game, the ant can look and touch again (the 8 Dec agent can choose at several time points)
            self.eating, self.wrong = False, False
            if self.game == "colour":
                self.outcome = None
                self.near_count = {a: 0 for a in ARMS}
        else:
            self.terminated = True

    def repeat_outcome(self):
        """Only with absorb_terminate = False: the ant stays in the arm it entered for another time step; it enters
        it again (10 env steps within 1 m), and the outcome shows again (with a new food_draw if one is set).
        Used for the 2016 agent, whose policies can 'stay' in an absorbing arm and get a new outcome there."""
        assert not self.absorb_terminate and self.entered_arm is not None
        self.outcome = None
        self.near_count = {a: 0 for a in ARMS}

    def _choose(self, arm, xy):
        self.chosen_ball = arm
        if self.outcome_mode == "rule":             # protocol 5.1: correct = the touched ball has the criterion ball's
            crit = rule_correct_arm(self.ball_colours)   # colour (two balls can share a colour)
            correct = self.ball_colours[ARMS.index(arm)] == self.ball_colours[ARMS.index(crit)]
        else:                                        # data: correct with prob 1/3, independent of the rule
            correct = bool(self._rng.random() < 1 / 3)
        self.outcome = "correct" if correct else "wrong"
        if correct:
            self._start_eating(arm)
        else:
            self.wrong, self.wrong_t = True, 0
            self.data.mocap_pos[self._ring_mocap] = [xy[0], xy[1], 0.0]

    def _info(self, action):
        """Probe-only keys (never model inputs). Integers so they store cleanly in H5; -1 = none.
        Arm indices follow ARMS (0 left = A, 1 centre = C, 2 right = B); place indices follow PLACES (H, C, A, B)."""
        xy = self.get_xy()
        p = self._place_of(xy)
        return dict(
            game=self.game,
            layout=LAYOUTS.index(self.layout),
            random_objects=bool(self.random_objects),
            obj_xy=self.obj_xy(),
            place=PLACES.index(p) if p else -1,
            eating=bool(self.eating),
            eat_phase=(self.eat_t / EAT_STEPS) if self.eating else -1.0,
            no_food=bool(self.wrong),
            wrong=bool(self.wrong),                  # same as no_food (older name)
            cue_id=CUES.index(self.cue) if self.cue else -1,
            context=ARMS.index(self.context) if self.context else -1,
            food_arm=ARMS.index(self.food_arm) if self.food_arm else -1,
            ball_colours=np.array([COLOURS.index(c) for c in self.ball_colours] if self.ball_colours else [-1] * 3),
            chosen_ball=ARMS.index(self.chosen_ball) if self.chosen_ball else -1,
            outcome={None: -1, "wrong": 0, "correct": 1}[self.outcome],
            xy=xy,
            action=np.asarray(action, dtype=np.float32),
        )
