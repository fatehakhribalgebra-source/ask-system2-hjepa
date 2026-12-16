"""First-person PointMaze Large (12 Dec 2026): our rebuild of the content-geometry paper's egocentric PointMaze.

The paper releases no data and no environment code, so this is a rebuild from its description and video:
  - walls and floor: the D4RL Large layout (LARGE_MAZE in system2/ts_compat/maze_model_mj3.py, copied below),
    same frame as that file: maze row w, column h -> wall box centred at (w + 1, h + 1), cells 1 m;
  - walls taller than the eye (0.6 m), coloured by region (6 regions, one hue each, small per-block lightness
    jitter fixed by the layout), so corridors look different, as in the paper's video;
  - a unicycle: action = (forward, turn) in [-1, 1]^2 -> target forward speed MAX_V and yaw rate MAX_W, tracked by
    velocity actuators on (x, y, yaw); the body is the PointMaze particle (sphere r = 0.1), so walls stop it;
  - a camera on the agent at eye height EYE looking along its heading, fovy 90, square frames (default 224 px).
One env step = 0.05 s (5 physics steps of 10 ms, as PointMaze). The plan's model step is 5 env steps.

Objects (the plan's Split world): cue A = amber ball, cue B = violet block (they differ in shape as well as colour,
since DINOv2 is nearly colour-blind), food = a yellow cheese wedge. The objects never change; only their places do.
At reset each object is present with probability P_PRESENT (default 1/2), independently, and when present sits in a
random free cell (distinct cells), set against a wall of that cell (see spot), and is solid (frictionless), so
the agent slides past rather than driving through it. Presence and place come from their own seeded stream, separate
from the start pose and the behaviour, so "what" carries no information about "where".

Eating: the agent within EAT_DIST of the food for DWELL env steps starts the eating scene for EAT_STEPS env steps
(the agent is frozen, the food shrinks, the scene flashes cycling colours, party lamps ring the agent and confetti
swirls in front of the camera), ported in spirit from the mouse world of 9 Dec. Afterwards the food grows back in
another random free cell (only in episodes where food is present). An empty spot shows nothing: there is no
"no food" picture.

    from envs.pointmaze_ego.world import EgoMaze
    env = EgoMaze(size=224)
    obs = env.reset(seed=1, obj_seed=2)
    obs, info = env.step([1.0, 0.0])    # env.render() -> (224, 224, 3) uint8 eye-level view
"""
from __future__ import annotations

import colorsys
from collections import deque

import mujoco
import numpy as np

# D4RL / temporal-straightening Large maze, identical to system2/ts_compat/maze_model_mj3.py LARGE_MAZE.
LARGE_MAZE = ("############\\#OOOO#OOOOO#\\#O##O#O#O#O#\\#OOOOOO#OOO#\\#O####O###O#\\#OO#O#OOOOO#"
              "\\##O#O#O#O###\\#OO#OOO#OGO#\\############")
# D4RL Medium, identical to MEDIUM_MAZE of the same file (the content-geometry paper's larger maze)
MEDIUM_MAZE = "########\\#OO##OO#\\#OO#OOO#\\##OOO###\\#OO#OOO#\\#O#OO#O#\\#OOO#OG#\\########"
MAZES = {"large": LARGE_MAZE, "medium": MEDIUM_MAZE}

MAX_V, MAX_W = 1.5, 3.0           # m/s, rad/s (about 15 env steps per 1 m cell)
SUBSTEPS, DT = 5, 0.01            # env step = 0.05 s, as PointMaze (frame_skip 5, timestep 0.01)
R_AGENT = 0.1                     # PointMaze particle radius
WALL_H = 0.6                      # wall height (m); the eye is below it, so the view never sees over a wall
EYE = 0.3                         # camera height (m)
FOVY = 90.0
EAT_DIST, DWELL, EAT_STEPS = 0.3, 10, 30
P_PRESENT = 0.5
OBJ_NAMES = ("cue_a", "cue_b", "food")          # amber ball, violet block, cheese wedge
N_CONFETTI, N_LAMPS = 16, 8

# region hues (6 regions: 2 bands of rows x 3 bands of columns); saturated but not neon
REGION_RGB = [(0.80, 0.25, 0.22), (0.90, 0.62, 0.15), (0.30, 0.65, 0.28),
              (0.20, 0.62, 0.72), (0.28, 0.35, 0.80), (0.70, 0.30, 0.68)]


def parse(maze_str):
    rows = maze_str.split("\\")
    return np.array([[c == "#" for c in r] for r in rows], bool)      # True = wall; G and O are free


def _f(v):
    return " ".join(f"{x:.4g}" for x in np.ravel(v))


class EgoMaze:
    def __init__(self, maze="large", size=224, p_present=P_PRESENT, layout_seed=0, top_size=0, walls="region", cue_b="block", celebrate=True, flag=False):
        self.wall = parse(MAZES[maze])
        self.size, self.p_present, self.top_size = size, p_present, top_size
        # 'paper': camera and walls measured from the paper's Figure 1a and the authors' Large tour video (14 Dec 2026)
        self.wall_h, self.eye = (0.75, 0.2) if walls == "paper" else (WALL_H, EYE)
        self.celebrate = celebrate                         # False: eating only shrinks the food, no flashing scene
        self.flag = flag                                   # 15 Dec: cheese with holes; a small flag rises out of it while it is eaten
        self.cue_b = cue_b                                 # block (violet), pyramid (white) or column (white)
        self.walls = walls                                 # region: one hue per region; stripes: every block its own pattern
        self.free = [tuple(c) for c in np.argwhere(~self.wall)]           # (row, col) cells
        self._region = {}
        lay_rng = np.random.default_rng(layout_seed)
        self.model = mujoco.MjModel.from_xml_string(self._xml(lay_rng))
        self.data = mujoco.MjData(self.model)
        ext = self.model.stat.extent                       # znear / zfar are in units of the model extent:
        self.model.vis.map.znear, self.model.vis.map.zfar = 0.01 / ext, 60.0 / ext   # 1 cm near plane, no clipping
        self._ids()
        self.renderer = mujoco.Renderer(self.model, size, size)
        self._top = mujoco.Renderer(self.model, top_size, top_size) if top_size else None
        m = self.model
        self._base = (m.mat_rgba.copy(), m.mat_emission.copy(), m.geom_rgba.copy(),
                      m.vis.headlight.diffuse.copy(), m.vis.headlight.ambient.copy())
        self._food_size = m.geom_size[self.obj_geoms[2]].copy()
        self._dist = self._all_pairs()
        self.present = np.zeros(3, bool)
        self.eat_t, self.near_t, self.t = -1, 0, 0

    # ------------------------------------------------------------------------------------------------ layout
    def region(self, cell):
        nr, nc = self.wall.shape
        return int(cell[0] >= nr // 2) * 3 + int(min(2, cell[1] * 3 // nc))

    def centre(self, cell):
        return np.array([cell[0] + 1.0, cell[1] + 1.0])

    def cell_of(self, xy):
        c = (int(np.clip(np.rint(xy[0] - 1), 0, self.wall.shape[0] - 1)),
             int(np.clip(np.rint(xy[1] - 1), 0, self.wall.shape[1] - 1)))
        if self.wall[c]:                                    # at a corner: nearest free neighbour
            c = min(self.free, key=lambda f: np.hypot(f[0] + 1 - xy[0], f[1] + 1 - xy[1]))
        return c

    def _nbrs(self, c):
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + d[0], c[1] + d[1])
            if 0 <= n[0] < self.wall.shape[0] and 0 <= n[1] < self.wall.shape[1] and not self.wall[n]:
                yield n

    def _all_pairs(self):
        """BFS path distance (cells) between every pair of free cells; and a next-cell table for routing."""
        idx = {c: i for i, c in enumerate(self.free)}
        D = np.full((len(self.free),) * 2, -1, int)
        for i, s in enumerate(self.free):
            D[i, i], q = 0, deque([s])
            while q:
                u = q.popleft()
                for n in self._nbrs(u):
                    if D[i, idx[n]] < 0:
                        D[i, idx[n]] = D[i, idx[u]] + 1
                        q.append(n)
        self._idx = idx
        return D

    def bfs(self, a, b):
        return int(self._dist[self._idx[a], self._idx[b]])

    def path(self, a, b):
        """cells from a to b (inclusive) along a shortest path."""
        out = [a]
        while out[-1] != b:
            out.append(min(self._nbrs(out[-1]), key=lambda n: self.bfs(n, b)))
        return out

    # ------------------------------------------------------------------------------------------------ model
    def _paper_walls(self, rng):
        """their look: two colours per block from a small bright palette; horizontal stripes, vertical stripes or a 2 x 2
        checkerboard (thin boxes 1 mm proud of the block, no collision). No two blocks are the same."""
        pal = np.array([(255, 148, 46), (48, 191, 255), (255, 38, 255), (39, 255, 39), (143, 61, 255), (255, 40, 80),
                        (190, 200, 185), (242, 222, 38), (43, 247, 206), (205, 222, 255)]) / 255
        out, H, seen = [], self.wall_h, set()
        for r, c in np.argwhere(self.wall):
            while True:
                a, b = rng.permutation(len(pal))[:2]
                kind, n = ("h", "v", "check")[rng.integers(3)], int(rng.integers(1, 4))
                key = (a, b, kind, n if kind != "check" else 0)
                if key not in seen:
                    seen.add(key)
                    break
            x, y = r + 1.0, c + 1.0
            out.append(f'<geom name="wall_{r}_{c}" type="box" pos="{x} {y} {H / 2}" size="0.5 0.5 {H / 2}" rgba="{_f(pal[a])} 1" '
                       f'group="1" contype="1" conaffinity="1"/>')
            geom = lambda p, s: out.append(f'<geom type="box" pos="{_f(p)}" size="{_f(s)}" rgba="{_f(pal[b])} 1" group="2" '
                                           f'contype="0" conaffinity="0"/>')
            if kind == "check":
                for s in (-1, 1):
                    geom((x, y + 0.25 * s, H / 2 + H / 4 * s), (0.501, 0.249, H / 4))
                    geom((x + 0.25 * s, y, H / 2 + H / 4 * s), (0.249, 0.501, H / 4))
                continue
            for k in range(n):                                   # n stripes of the second colour, all bands equally wide
                t, half = (2 * k + 1.5) / (2 * n + 1), 0.5 / (2 * n + 1)
                if kind == "v":
                    geom((x, y - 0.5 + t, H / 2), (0.501, half, H / 2 + 0.001))
                    geom((x - 0.5 + t, y, H / 2), (half, 0.501, H / 2 + 0.001))
                else:
                    geom((x, y, t * H), (0.501, 0.501, half * H))
        return out

    def _striped(self, rng):
        """wall blocks in two well-separated random hues, 1-3 stripes, vertical or horizontal (thin boxes 1 mm proud of
        the block, no collision), so every block looks different from every other."""
        out, H2 = [], WALL_H / 2
        for r, c in np.argwhere(self.wall):
            h = rng.random()
            rgb = [colorsys.hsv_to_rgb(x % 1, rng.uniform(0.7, 1), rng.uniform(0.55, 1)) for x in (h, h + rng.uniform(0.25, 0.75))]
            x, y = r + 1.0, c + 1.0
            out.append(f'<geom name="wall_{r}_{c}" type="box" pos="{x} {y} {H2}" size="0.5 0.5 {H2}" rgba="{_f(rgb[0])} 1" '
                       f'group="1" contype="1" conaffinity="1"/>')
            n, vertical = int(rng.integers(1, 4)), rng.random() < 0.5
            geom = lambda p, s: out.append(f'<geom type="box" pos="{_f(p)}" size="{_f(s)}" rgba="{_f(rgb[1])} 1" group="2" '
                                           f'contype="0" conaffinity="0"/>')
            for k in range(n):
                t, half = (k + 1) / (n + 1), rng.uniform(0.2, 0.35) / (n + 1)
                if vertical:
                    geom((x, y - 0.5 + t, H2), (0.501, half, H2 + 0.001))
                    geom((x - 0.5 + t, y, H2), (half, 0.501, H2 + 0.001))
                else:
                    geom((x, y, t * WALL_H), (0.501, 0.501, half * WALL_H))
        return out

    def _xml(self, rng):
        walls = []
        for r, c in np.argwhere(self.wall):
            base = np.array(REGION_RGB[self.region((r, c))])
            rgb = np.clip(base * (0.88 + 0.24 * rng.random()), 0, 1)
            walls.append(f'<geom name="wall_{r}_{c}" type="box" pos="{r + 1.0} {c + 1.0} {WALL_H / 2}" '
                         f'size="0.5 0.5 {WALL_H / 2}" rgba="{_f(rgb)} 1" material="m_wall" group="1" '
                         f'contype="1" conaffinity="1"/>')
        floor = (".55 .55 .52", ".42 .42 .40")
        if self.walls == "stripes":                         # as the content-geometry paper's Figure 1a: every wall block
            walls, floor = self._striped(rng), (".16 .17 .18", ".07 .08 .09")     # has two colours and its own stripes
        sky = (".75 .82 .9", ".95 .95 .95")
        if self.walls == "paper":
            walls, floor, sky = self._paper_walls(rng), (".13 .14 .17", ".055 .065 .08"), (".35 .52 .69", ".27 .4 .54")
        conf = "".join(f'<body name="conf{i}" mocap="true" pos="0 0 -5"><geom type="box" size=".025 .025 .004" '
                       f'contype="0" conaffinity="0" group="2" rgba="1 1 1 1"/></body>' for i in range(N_CONFETTI))
        lamps = "".join(f'<body name="lamp{i}" mocap="true" pos="0 0 -5"><geom type="sphere" size=".05" '
                        f'contype="0" conaffinity="0" group="2" material="m_glow" rgba="1 1 1 1"/></body>'
                        for i in range(N_LAMPS))
        party = "".join(f'<light name="party{i}" pos="0 0 -5" dir="0 0 -1" diffuse="0 0 0" castshadow="false"/>'
                        for i in range(4))
        # cheese wedge: a triangular prism, 0.30 long, 0.22 wide, 0.16 high at the back
        wedge = "-.15 -.11 0  .15 -.11 0  -.15 -.11 .16  -.15 .11 0  .15 .11 0  -.15 .11 .16"
        cue_b = ('<geom type="mesh" mesh="pyramid" rgba="1 1 1 1"' if self.cue_b == "pyramid" else   # 15 Dec: a white column (cylinder,
                 '<geom type="cylinder" size=".12 .25" pos="0 0 .25" rgba="1 1 1 1"' if self.cue_b == "column" else   # 0.5 m tall, below the walls)
                 '<geom type="box" size=".13 .13 .13" pos="0 0 .13" rgba=".55 .2 .85 1"') + ' contype="1" conaffinity="1" friction="0 0 0" group="2"/>'
        holes, flag = "", ""
        if self.flag:
            disc = lambda p, r, e: (f'<geom type="cylinder" size="{r} .002" pos="{p}" euler="{e}" rgba=".55 .36 .05 1" contype="0" '
                                    f'conaffinity="0" group="2"/>')
            for s in (-1, 1):                               # on both triangular sides, the back, and the slope
                holes += "".join(disc(f"{x} {s * .11} {z}", r, "1.5708 0 0") for x, z, r in ((-.11, .085, .022), (-.06, .04, .026), (.02, .03, .018), (-.12, .03, .014)))
            holes += "".join(disc(f"-.15 {y} {z}", r, "0 1.5708 0") for y, z, r in ((-.05, .1, .028), (.05, .06, .032), (-.04, .035, .016)))
            holes += "".join(disc(f"{x} {y} {.08 - x * .16 / .3:.4f}", r, "0 .4900 0") for x, y, r in ((-.08, -.04, .028), (-.02, .05, .032), (.06, -.03, .022)))
            # a pole and a 4 x 3 black and white chequered cloth (no wall looks like it)
            cloth = "".join(f'<geom type="box" size=".003 .025 .025" pos="0 {-.075 + .05 * i:.3f} {.2 + .05 * j:.3f}" rgba="{"1 1 1" if (i + j) % 2 else ".03 .03 .03"} 1" '
                            f'contype="0" conaffinity="0" group="2"/>' for i in range(4) for j in range(3))
            flag = (f'<body name="flag" mocap="true" pos="0 0 -5"><geom type="cylinder" size=".006 .17" pos="0 0 .17" rgba=".9 .9 .9 1" '
                    f'contype="0" conaffinity="0" group="2"/>{cloth}</body>')
        return f"""
<mujoco model="pointmaze_ego">
  <compiler angle="radian"/>
  <option timestep="{DT}" gravity="0 0 0" integrator="implicitfast"/>
  <visual><headlight ambient=".35 .35 .35" diffuse=".75 .75 .75" specular=".05 .05 .05"/>
          <map znear=".01" zfar="60"/><quality shadowsize="0"/><global offwidth="640" offheight="640"/></visual>
  <asset>
    <texture name="t_floor" type="2d" builtin="checker" rgb1="{floor[0]}" rgb2="{floor[1]}" width="64" height="64"/>
    <texture name="t_wall" type="2d" builtin="gradient" rgb1="1 1 1" rgb2=".72 .72 .72" width="64" height="64"/>
    <texture name="t_sky" type="skybox" builtin="gradient" rgb1="{sky[0]}" rgb2="{sky[1]}" width="64" height="64"/>
    <material name="m_floor" texture="t_floor" texrepeat="24 24"/>
    <material name="m_wall" texture="t_wall" texrepeat="1 1"/>
    <material name="m_glow" emission="1"/>
    <mesh name="wedge" vertex="{wedge}"/>
    <mesh name="pyramid" vertex="-.15 -.15 0  .15 -.15 0  -.15 .15 0  .15 .15 0  0 0 .32"/>
  </asset>
  <worldbody>
    <light name="sun" pos="6 6 8" dir="0 0 -1" diffuse=".35 .35 .35" castshadow="false"/>
    {party}
    <geom name="floor" type="plane" size="20 20 .1" pos="6 6.5 0" material="m_floor" contype="1" conaffinity="0"/>
    {''.join(walls)}
    <body name="agent" pos="0 0 {R_AGENT}">   <!-- slide qpos = world xy -->
      <joint name="ax" type="slide" axis="1 0 0" armature=".1"/>
      <joint name="ay" type="slide" axis="0 1 0" armature=".1"/>
      <joint name="ayaw" type="hinge" axis="0 0 1" armature=".05"/>
      <geom name="agent_geom" type="sphere" size="{R_AGENT}" rgba=".2 .2 .9 1" group="3" contype="1" conaffinity="1"
            friction="0 0 0"/>
      <camera name="ego" pos="0 0 {self.eye - R_AGENT}" xyaxes="0 -1 0 0 0 1" fovy="{FOVY}"/>
    </body>
    <body name="cue_a" mocap="true" pos="0 0 -5">
      <geom type="sphere" size=".15" pos="0 0 .15" rgba=".95 .6 .1 1" contype="1" conaffinity="1" friction="0 0 0" group="2"/></body>
    <body name="cue_b" mocap="true" pos="0 0 -5">
      {cue_b}</body>
    <body name="food" mocap="true" pos="0 0 -5">
      <geom type="mesh" mesh="wedge" rgba="1 .85 .2 1" contype="1" conaffinity="1" friction="0 0 0" group="2"/>{holes}</body>
    {flag}
    {conf}{lamps}
    <camera name="top" pos="5 6.5 16" xyaxes="0 -1 0 1 0 0" fovy="50"/>
  </worldbody>
  <actuator>
    <velocity name="vx" joint="ax" kv="60" ctrlrange="-2 2" ctrllimited="true"/>
    <velocity name="vy" joint="ay" kv="60" ctrlrange="-2 2" ctrllimited="true"/>
    <velocity name="vw" joint="ayaw" kv="2" ctrlrange="-5 5" ctrllimited="true"/>
  </actuator>
</mujoco>"""

    def _ids(self):
        m = self.model
        nid = lambda t, n: mujoco.mj_name2id(m, t, n)
        B = mujoco.mjtObj.mjOBJ_BODY
        self.obj_mocap = [m.body_mocapid[nid(B, n)] for n in OBJ_NAMES]
        self.obj_geoms = [int(np.flatnonzero(m.geom_bodyid == nid(B, n))[0]) for n in OBJ_NAMES]
        self.conf_mocap = [m.body_mocapid[nid(B, f"conf{i}")] for i in range(N_CONFETTI)]
        self.conf_geoms = [int(np.flatnonzero(m.geom_bodyid == nid(B, f"conf{i}"))[0]) for i in range(N_CONFETTI)]
        self.lamp_mocap = [m.body_mocapid[nid(B, f"lamp{i}")] for i in range(N_LAMPS)]
        self.lamp_geoms = [int(np.flatnonzero(m.geom_bodyid == nid(B, f"lamp{i}"))[0]) for i in range(N_LAMPS)]
        self.party = [nid(mujoco.mjtObj.mjOBJ_LIGHT, f"party{i}") for i in range(4)]
        self.flag_mocap = m.body_mocapid[nid(B, "flag")] if self.flag else None
        self.cam = nid(mujoco.mjtObj.mjOBJ_CAMERA, "ego")
        self.top_cam = nid(mujoco.mjtObj.mjOBJ_CAMERA, "top")
        self.wall_geoms = np.array([g for g in range(m.ngeom) if m.geom_group[g] == 1])

    # ------------------------------------------------------------------------------------------------ state
    def xy(self):
        return self.data.qpos[:2].copy()

    def yaw(self):
        return float(self.data.qpos[2])

    def obj_xy(self, i):
        return self.data.mocap_pos[self.obj_mocap[i]][:2].copy()

    def _put(self, i, xy):
        self.data.mocap_pos[self.obj_mocap[i]] = [xy[0], xy[1], 0.0] if xy is not None else [0, 0, -5]

    def reset(self, seed=None, obj_seed=None, start=None, yaw=None, present=None, cells=None):
        """seed: start pose. obj_seed: its own stream for object presence and places (independent of seed).
        present: optional (3,) bool to force presence; cells: optional dict {i: cell} to force places (the cue-food
        game keeps its own placement this way)."""
        rng = np.random.default_rng(seed)
        self.obj_rng = np.random.default_rng(obj_seed)
        orng = self.obj_rng
        d, m = self.data, self.model
        mujoco.mj_resetData(m, d)
        self._restore_look()
        pres = orng.random(3) < self.p_present if present is None else np.asarray(present, bool)
        pick = orng.permutation(len(self.free))
        self.present = pres
        self.obj_cells = {}
        k = 0
        for i in range(3):
            if not pres[i]:
                self._put(i, None)
                continue
            c = cells[i] if cells and i in cells else self.free[pick[k]]
            k += 1
            self.obj_cells[i] = c
            self._put(i, self.spot(c, orng))
        start = self.free[rng.integers(len(self.free))] if start is None else start
        p = self.centre(start) + rng.uniform(-0.3, 0.3, 2)
        d.qpos[:3] = [p[0], p[1], rng.uniform(-np.pi, np.pi) if yaw is None else yaw]
        m.geom_size[self.obj_geoms[2]] = self._food_size
        self.eat_t, self.near_t, self.t, self.meals = -1, 0, 0, 0
        mujoco.mj_forward(m, d)
        return self.obs()

    # ------------------------------------------------------------------------------------------------ step
    def step(self, action):
        d, m = self.data, self.model
        a = np.clip(np.asarray(action, float), -1, 1)
        info = dict(food_eaten=False, eat_done=False)
        if self.eat_t >= 0:                                 # eating: frozen, celebrate
            a = np.zeros(2)
            if self.celebrate:
                self._celebrate(self.eat_t)
            elif self.flag:
                self._raise_flag(self.eat_t)
            k = self.eat_t / EAT_STEPS
            m.geom_size[self.obj_geoms[2]] = self._food_size * max(0.05, 1 - k)
            self.eat_t += 1
            if self.eat_t >= EAT_STEPS:
                self.eat_t, self.near_t = -1, 0
                self._restore_look()
                m.geom_size[self.obj_geoms[2]] = self._food_size
                self._regrow_food()
                info["eat_done"] = True
        for _ in range(SUBSTEPS):
            yaw = d.qpos[2]
            d.ctrl[:] = [a[0] * MAX_V * np.cos(yaw), a[0] * MAX_V * np.sin(yaw), a[1] * MAX_W]
            mujoco.mj_step(m, d)
        self.t += 1
        if self.eat_t < 0 and self.present[2]:
            v = self.obj_xy(2) - self.xy()
            near = np.linalg.norm(v) < (0.4 if self.flag else EAT_DIST)      # flag: the solid cheese leaves only 5-9 cm of room at 0.3
            if self.flag:                                   # it eats only what is in front of it, so it always sees the flag come up
                near = near and abs((np.arctan2(v[1], v[0]) - self.yaw() + np.pi) % (2 * np.pi) - np.pi) < np.radians(30)
            self.near_t = self.near_t + 1 if near else 0
            if self.near_t >= DWELL:
                self.eat_t, self.meals = 0, self.meals + 1
                info["food_eaten"] = True
        return self.obs(), info

    def spot(self, cell, rng):
        """a random point in the cell, set against one of its walls (0.3 m from the centre, +-0.2 m along the wall),
        or in a corner that touches a wall diagonally, so the corridor's middle stays clear and the driving agent
        passes beside the object rather than through it."""
        r, c = cell
        sides = [(dr, dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)) if self.wall[r + dr, c + dc]]
        if sides:
            dr, dc = sides[rng.integers(len(sides))]
            along = rng.uniform(-0.2, 0.2)
            off = np.array([0.3 * dr + along * (dc != 0), 0.3 * dc + along * (dr != 0)])
        else:
            corners = [(dr, dc) for dr in (1, -1) for dc in (1, -1) if self.wall[r + dr, c + dc]] or [(1, 1)]
            dr, dc = corners[rng.integers(len(corners))]
            off = np.array([0.3 * dr, 0.3 * dc]) + rng.uniform(-0.05, 0.05, 2)
        return self.centre(cell) + off

    def _regrow_food(self):
        here = self.cell_of(self.xy())
        taken = {c for i, c in self.obj_cells.items() if i != 2}
        cand = [c for c in self.free if c not in taken and self.bfs(c, here) >= 2]
        c = cand[self.obj_rng.integers(len(cand))]
        self.obj_cells[2] = c
        self._put(2, self.spot(c, self.obj_rng))

    # ------------------------------------------------------------------------------------------------ looks
    def _raise_flag(self, t):
        """the flag comes up out of the cheese in 6 env steps and stays up until the meal ends, its cloth turned to the agent"""
        d, p = self.data, self.obj_xy(2)
        v = p - self.xy()
        a = np.arctan2(v[1], v[0])
        d.mocap_pos[self.flag_mocap] = [p[0], p[1], -0.34 * max(0.0, 1 - (t + 1) / 6)]
        d.mocap_quat[self.flag_mocap] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]

    def _celebrate(self, t):
        m, d = self.model, self.data
        hue = (t * 0.11) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1)
        pulse = 0.5 + 0.5 * np.sin(t * 0.9)
        m.mat_rgba[:] = self._base[0] * np.array([0.4 + 0.9 * r, 0.4 + 0.9 * g, 0.4 + 0.9 * b, 1])
        m.mat_emission[:] = self._base[1] + 0.2 + 0.3 * pulse
        m.geom_rgba[self.wall_geoms, :3] = self._base[2][self.wall_geoms, :3] * (0.5 + 0.8 * np.array([r, g, b]))
        m.vis.headlight.diffuse[:] = np.array([r, g, b]) * (0.6 + 0.6 * pulse)
        m.vis.headlight.ambient[:] = np.array([r, g, b]) * 0.35 + 0.15
        c, yaw = self.xy(), self.yaw()
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        for j, li in enumerate(self.party):
            rr, gg, bb = colorsys.hsv_to_rgb((hue + j / 4) % 1, 1, 1)
            m.light_pos[li] = [c[0] + 0.4 * np.cos(j * 1.57), c[1] + 0.4 * np.sin(j * 1.57), 0.55]
            m.light_diffuse[li] = np.array([rr, gg, bb]) * (2.0 if (t + j) % 4 < 3 else 0.6)
        for i, mc in enumerate(self.lamp_mocap):            # a ring of glowing lamps around the agent
            ang = i * 2 * np.pi / N_LAMPS + t * 0.2
            d.mocap_pos[mc] = [c[0] + 0.45 * np.cos(ang), c[1] + 0.45 * np.sin(ang), 0.2 + 0.08 * np.sin(t * 0.7 + i)]
            m.geom_rgba[self.lamp_geoms[i]] = [*colorsys.hsv_to_rgb((hue + i / N_LAMPS) % 1, 0.9, 1), 1]
        ctr = c + 0.45 * fwd                                 # confetti swirl in front of the camera
        for i, mc in enumerate(self.conf_mocap):
            ang = i * 2 * np.pi / N_CONFETTI + t * 0.35
            rad = 0.08 + 0.16 * ((i % 4) / 4) + 0.08 * t / EAT_STEPS
            d.mocap_pos[mc] = [ctr[0] + rad * np.cos(ang), ctr[1] + rad * np.sin(ang),
                               0.08 + 0.4 * (((i * 0.37) + t * 0.05) % 1.0)]
            q = np.array([np.cos(ang), np.sin(ang), 0.3, 0.1])
            d.mocap_quat[mc] = q / np.linalg.norm(q)
            m.geom_rgba[self.conf_geoms[i]] = [*colorsys.hsv_to_rgb((hue + i / N_CONFETTI) % 1, 1, 1), 1]
        mujoco.mj_forward(m, d)

    def _restore_look(self):
        m, d = self.model, self.data
        m.mat_rgba[:], m.mat_emission[:], m.geom_rgba[:] = self._base[0], self._base[1], self._base[2]
        m.vis.headlight.diffuse[:], m.vis.headlight.ambient[:] = self._base[3], self._base[4]
        for li in self.party:
            m.light_diffuse[li] = 0
        for mc in self.conf_mocap + self.lamp_mocap:
            d.mocap_pos[mc] = [0, 0, -5]
        if self.flag:
            d.mocap_pos[self.flag_mocap] = [0, 0, -5]

    # ------------------------------------------------------------------------------------------------ observation
    def render(self, cam="ego"):
        r = self.renderer if cam == "ego" else self._top
        r.update_scene(self.data, camera=self.cam if cam == "ego" else self.top_cam)
        return r.render().copy()

    def proprio(self):
        """(6,) like the mouse world: cos/sin yaw, forward and side speed / MAX_V, yaw rate / MAX_W, eating flag."""
        vx, vy, w = self.data.qvel[:3]
        yaw = self.yaw()
        fwd = vx * np.cos(yaw) + vy * np.sin(yaw)
        side = -vx * np.sin(yaw) + vy * np.cos(yaw)
        return np.array([np.cos(yaw), np.sin(yaw), fwd / MAX_V, side / MAX_V, w / MAX_W, float(self.eat_t >= 0)],
                        np.float32)

    def visible(self):
        """(3,) bool: object present, inside the horizontal field of view, within 8 m, and not hidden by a wall
        (ray from the eye to the object's centre). Ground truth for coverage checks, never shown to the agent."""
        out = np.zeros(3, bool)
        eye = np.array([*self.xy(), self.eye])
        yaw = self.yaw()
        half = np.radians(FOVY) / 2                          # square frames: horizontal fov = vertical fov
        geomgroup = np.array([0, 1, 0, 0, 0, 0], np.uint8)   # walls only
        gid = np.zeros(1, np.int32)
        for i in range(3):
            if not self.present[i]:
                continue
            p = np.array([*self.obj_xy(i), 0.13])
            v = p - eye
            dist = np.linalg.norm(v[:2])
            if dist > 8 or dist < 0.05:
                continue
            ang = (np.arctan2(v[1], v[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
            if abs(ang) > half:
                continue
            u = v / np.linalg.norm(v)
            hit = mujoco.mj_ray(self.model, self.data, eye, u, geomgroup, 1, -1, gid)
            out[i] = hit < 0 or hit > np.linalg.norm(v)
        return out

    def obs(self):
        return dict(proprio=self.proprio(), xy=self.xy().astype(np.float32), yaw=np.float32(self.yaw()),
                    eating=np.float32(self.eat_t >= 0), eat_phase=np.float32(max(self.eat_t, 0) / EAT_STEPS))
