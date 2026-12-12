# Copied from envs/mouse/world.py @ mouse-env-2026-12-09 3566c2a (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Mouse world (9 Dec 2026): a mouse walks forest paths of a big maze, pushes toys, finds food and celebrates.

The maze has no walls: every closed edge of the layout is a strip of forest (trees, bushes, rocks; each zone of the
maze has its own kind of forest), with an invisible barrier inside it so the mouse stays on the paths, as in AntMaze.
Turns are often rounded into curves; clearings hold rocks, logs, mushrooms and movable toys (balls, blocks, drums).

Control (continuous, like AntMaze): action = (forward, turn) in [-1, 1]^2 -> target forward speed (MAX_V m/s) and yaw
rate (MAX_W rad/s), tracked by velocity actuators. One env step = 0.05 s (10 physics steps of 5 ms).

Food: when the mouse's nose reaches a food item it EATS for EAT_STEPS env steps: the mouse stops and nibbles (head
nods), the food shrinks, coloured party lights flash, the scene glows in cycling colours and confetti swirls around the
mouse. That celebration is a distinct, visible state: later System 2 can read "food found" from the latent alone
(||z - z_food|| small), with no symbol from a game master.

    from ask.envs.mouse.world import MouseWorld
    env = MouseWorld(layout="maze", seed=0)
    obs = env.reset(seed=1)
    obs, info = env.step([1.0, 0.0])   # obs["ego"]: (224, 224, 3) uint8 mouse's-eye view
"""
import colorsys
from pathlib import Path

import mujoco
import numpy as np

from . import layout as L
from .textures import build_all

ROOT = Path(__file__).resolve().parents[3]
TEX_DIR = ROOT / "data" / "mouse" / "textures"
MAX_V, MAX_W = 0.7, 3.0          # m/s, rad/s
SUBSTEPS, DT = 10, 0.005
EAT_STEPS = 30                   # 1.5 s of eating + celebration
N_CONFETTI = 16
N_PARTY = 4
N_LAMPS = 10
EAT_DIST = 0.16                  # nose to food (m)

# forest kinds, one per zone: (trunk rgba, canopy material, canopy rgba tint, shape)
ZONE_KINDS = [
    dict(name="oak", trunk="bark", canopy="leaves", tint=(1, 1, 1, 1), shape="round"),
    dict(name="maple", trunk="bark", canopy="autumn", tint=(1, 1, 1, 1), shape="round"),
    dict(name="pine", trunk="bark", canopy="leaves", tint=(0.45, 0.7, 0.5, 1), shape="pine"),
    dict(name="birch", trunk="birch", canopy="leaves", tint=(1.2, 1.25, 0.9, 1), shape="tall"),
    dict(name="blossom", trunk="bark", canopy="foliage", tint=(1.0, 0.62, 0.78, 1), shape="round"),
    dict(name="magic", trunk="bark", canopy="foliage", tint=(0.62, 0.42, 0.95, 1), shape="round"),
    dict(name="golden", trunk="birch", canopy="foliage", tint=(1.0, 0.85, 0.25, 1), shape="tall"),
    dict(name="bushland", trunk="bark", canopy="leaves", tint=(0.8, 1.1, 0.7, 1), shape="bush"),
    dict(name="rocky", trunk="bark", canopy="leaves", tint=(0.7, 0.9, 0.6, 1), shape="rocks"),
]


def _f(v):
    return " ".join(f"{x:.4g}" for x in np.ravel(v))


class _XML:
    def __init__(self):
        self.geoms, self.bodies, self.n = [], [], 0

    def g(self, **kw):
        self.n += 1
        kw.setdefault("name", f"g{self.n}")
        self.geoms.append("<geom " + " ".join(f'{k}="{_f(v) if not isinstance(v, str) else v}"' for k, v in kw.items()) + "/>")


class MouseWorld:
    def __init__(self, layout="maze", seed=0, size=224, views=("ego",), n_food=6, n_toys=None, maze_w=10, maze_h=10):
        self.size, self.views, self.n_food = size, tuple(views), n_food
        if n_toys is None:
            n_toys = 0 if layout == "tmaze" else 24          # the T-maze stays clean: only the cue and the food
        self.rng = np.random.default_rng(seed)
        self.lay = L.tmaze() if layout == "tmaze" else L.forest_maze(maze_w, maze_h, seed=seed)
        self.kind = layout
        tex = build_all(TEX_DIR)
        xml = self._build_xml(tex, n_toys)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        m = self.model
        ext = m.stat.extent
        m.vis.map.znear, m.vis.map.zfar = 0.01 / ext, 80.0 / ext
        self.renderer = mujoco.Renderer(m, size, size)
        self._renderers = {size: self.renderer}
        self.scene_opt = mujoco.MjvOption()
        self._ids()
        self._base_mat_rgba = m.mat_rgba.copy()
        self._base_mat_emi = m.mat_emission.copy()
        self._base_food_size = m.geom_size[self.food_geoms].copy()
        self._base_head = (m.vis.headlight.diffuse.copy(), m.vis.headlight.ambient.copy())

    # ----------------------------------------------------------------------------------------------- building
    def _plant(self, X, p, kind, rng, big=1.0):
        x, y = p
        sh = kind["shape"]
        tint = np.array(kind["tint"], float)
        if sh == "rocks" or rng.random() < 0.12:                              # a rock
            r = (0.12 + 0.18 * rng.random()) * big
            X.g(type="ellipsoid", size=[r, r * (0.6 + 0.5 * rng.random()), r * (0.5 + 0.4 * rng.random())],
                pos=[x, y, r * 0.3], euler=[0, 0, rng.random() * 3], material="m_rock",
                rgba=[0.8 + 0.3 * rng.random()] * 3 + [1], contype=0, conaffinity=0)
            return
        if sh == "bush" or rng.random() < 0.35:                               # a bush (1-3 balls)
            for _ in range(rng.integers(1, 4)):
                r = (0.16 + 0.12 * rng.random()) * big
                X.g(type="sphere", size=[r], pos=[x + 0.15 * rng.normal(), y + 0.15 * rng.normal(), r * 0.8],
                    material=f"m_{kind['canopy']}", rgba=np.clip(tint * (0.8 + 0.3 * rng.random()), 0, 4).tolist()[:3] + [1],
                    contype=0, conaffinity=0)
            return
        hgt = (0.9 + 0.8 * rng.random()) * big * (1.4 if sh == "tall" else 1.0)
        tr = 0.05 + 0.03 * rng.random()
        X.g(type="cylinder", size=[tr, hgt / 2], pos=[x, y, hgt / 2], material=f"m_{kind['trunk']}",
            contype=0, conaffinity=0)
        col = np.clip(tint * (0.85 + 0.3 * rng.random()), 0, 4).tolist()[:3] + [1]
        if sh == "pine":
            for k in range(3):
                r = (0.38 - 0.1 * k) * big
                X.g(type="ellipsoid", size=[r, r, 0.22 * big], pos=[x, y, hgt * 0.45 + k * 0.28 * big],
                    material=f"m_{kind['canopy']}", rgba=col, contype=0, conaffinity=0)
        else:
            for _ in range(rng.integers(1, 3)):
                r = (0.3 + 0.2 * rng.random()) * big
                X.g(type="ellipsoid", size=[r, r * (0.8 + 0.3 * rng.random()), r * 0.8],
                    pos=[x + 0.12 * rng.normal(), y + 0.12 * rng.normal(), hgt + 0.1 * rng.normal()],
                    material=f"m_{kind['canopy']}", rgba=col, contype=0, conaffinity=0)

    def _zone(self, p):
        lay = self.lay
        zx = int(np.clip(p[0] / (lay.w * L.CELL) * 3, 0, 2))
        zy = int(np.clip(p[1] / (lay.h * L.CELL) * 3, 0, 2))
        return ZONE_KINDS[self.zone_perm[zy * 3 + zx]]

    def _barrier(self, X, a, b, thick=0.34, h=0.4):
        a, b = np.asarray(a, float), np.asarray(b, float)
        c, d = (a + b) / 2, b - a
        ln = np.linalg.norm(d)
        X.g(type="box", size=[ln / 2 + thick / 2, thick / 2, h / 2], pos=[c[0], c[1], h / 2],
            euler=[0, 0, np.arctan2(d[1], d[0])], rgba=[0.3, 0.2, 0.1, 1], group=4, contype=1, conaffinity=1)

    def _build_xml(self, tex, n_toys):
        rng = np.random.default_rng(self.rng.integers(1 << 30))
        lay, X = self.lay, _XML()
        W, H = lay.w * L.CELL, lay.h * L.CELL
        self.zone_perm = rng.permutation(len(ZONE_KINDS))
        # ---- forest along every closed edge (midpoint + vertices), barrier inside it
        verts = set()
        for a, b in lay.edges():
            self._barrier(X, a, b)
            verts.add(tuple(np.round(a, 3))); verts.add(tuple(np.round(b, 3)))
            for t in (0.5,):
                p = np.array(a) + t * (np.array(b) - np.array(a)) + rng.normal(0, 0.04, 2)
                self._plant(X, p, self._zone(p), rng)
        for v in verts:
            self._plant(X, np.array(v) + rng.normal(0, 0.03, 2), self._zone(v), rng)
        # ---- curves: forest and barrier along the arc
        for cx, cy, r, a0, a1 in lay.curves:
            angs = np.linspace(a0, a1, 7)
            pts = np.stack([cx + (r + 0.12) * np.cos(angs), cy + (r + 0.12) * np.sin(angs)], 1)
            for i in range(len(pts) - 1):
                self._barrier(X, pts[i], pts[i + 1], thick=0.26)
            for p in pts[1:-1]:
                self._plant(X, p, self._zone(p), rng, big=0.8)
        # ---- surrounding forest outside the maze
        for _ in range(int(7 * (W + H))):
            while True:
                p = rng.uniform([-6, -6], [W + 6, H + 6])
                if not (-0.6 < p[0] < W + 0.6 and -0.6 < p[1] < H + 0.6):
                    break
            self._plant(X, p, self._zone(np.clip(p, 0, [W - 1e-3, H - 1e-3])), rng, big=1.0 + 0.8 * rng.random())
        # ---- dirt paths on every cell (clearings stay grass, with flowers)
        room_cells = {(x, y) for x0, y0, x1, y1 in lay.rooms for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
        for x in range(lay.w):
            for y in range(lay.h):
                if not lay.neighbours(x, y):
                    continue
                c = lay.centre(x, y)
                if (x, y) in room_cells:
                    for _ in range(6):
                        q = c + rng.uniform(-0.45, 0.45, 2)
                        X.g(type="sphere", size=[0.025], pos=[q[0], q[1], 0.02], contype=0, conaffinity=0,
                            rgba=[*colorsys.hsv_to_rgb(rng.random(), 0.7, 1.0), 1])
                    continue
                X.g(type="box", size=[0.3, 0.3, 0.002], pos=[c[0], c[1], 0.002], material="m_dirt", contype=0, conaffinity=0)
                for nx, ny in lay.neighbours(x, y):
                    if (nx, ny) > (x, y):
                        m = (c + lay.centre(nx, ny)) / 2
                        sx, sy = (0.22, 0.3) if nx != x else (0.3, 0.22)
                        X.g(type="box", size=[sx, sy, 0.002], pos=[m[0], m[1], 0.002], material="m_dirt",
                            contype=0, conaffinity=0)
        # ---- clearings: logs, stumps, mushrooms, boulders (static: things to play around)
        for x0, y0, x1, y1 in lay.rooms:
            for _ in range(3):
                p = rng.uniform([x0 + 0.3, y0 + 0.3], [x1 + 0.7, y1 + 0.7]) * L.CELL
                k = rng.integers(3)
                if k == 0:
                    X.g(type="capsule", size=[0.07, 0.25], pos=[p[0], p[1], 0.07], euler=[np.pi / 2, 0, rng.random() * 3],
                        material="m_bark", contype=1, conaffinity=1)
                elif k == 1:
                    X.g(type="cylinder", size=[0.05, 0.06], pos=[p[0], p[1], 0.06], rgba=[0.95, 0.9, 0.8, 1], contype=1, conaffinity=1)
                    X.g(type="ellipsoid", size=[0.14, 0.14, 0.06], pos=[p[0], p[1], 0.13],
                        rgba=[0.85, 0.15, 0.1, 1], contype=0, conaffinity=0)
                else:
                    X.g(type="cylinder", size=[0.12, 0.08], pos=[p[0], p[1], 0.08], material="m_bark", contype=1, conaffinity=1)
        # ---- movable toys (free bodies): in clearings first, then along the paths
        free_cells = [(x, y) for x in range(lay.w) for y in range(lay.h) if lay.neighbours(x, y)]
        toys = []
        for i in range(n_toys):
            cell = (list(room_cells)[rng.integers(len(room_cells))] if room_cells and i < n_toys // 2
                    else free_cells[rng.integers(len(free_cells))])
            p = lay.centre(*cell) + rng.uniform(-0.3, 0.3, 2)
            col = [*colorsys.hsv_to_rgb(rng.random(), 0.75, 0.95), 1]
            k = rng.integers(3)
            if k == 0:
                r = 0.04 + 0.05 * rng.random()
                g = f'<geom type="sphere" size="{r:.3f}" rgba="{_f(col)}" mass="0.05" contype="3" conaffinity="3" friction="0.6 0.005 0.0005"/>'
                z = r
            elif k == 1:
                s = 0.04 + 0.04 * rng.random()
                g = f'<geom type="box" size="{s:.3f} {s:.3f} {s:.3f}" rgba="{_f(col)}" mass="0.08" contype="3" conaffinity="3"/>'
                z = s
            else:
                r, hh = 0.04 + 0.03 * rng.random(), 0.05 + 0.03 * rng.random()
                g = f'<geom type="cylinder" size="{r:.3f} {hh:.3f}" rgba="{_f(col)}" mass="0.08" contype="3" conaffinity="3"/>'
                z = hh
            toys.append(f'<body name="toy{i}" pos="{p[0]:.3f} {p[1]:.3f} {z + 0.01:.3f}"><freejoint/>{g}</body>')
        # ---- food (mocap, not solid): cheese wedges, apples
        foods = []
        for i in range(self.n_food):
            if i % 2 == 0:
                g = f'<geom name="food{i}" type="box" size=".06 .045 .035" pos="0 0 .035" material="m_cheese" contype="0" conaffinity="0"/>'
            else:
                g = (f'<geom name="food{i}" type="sphere" size=".05" pos="0 0 .05" rgba=".85 .1 .1 1" contype="0" conaffinity="0"/>'
                     f'<geom name="stem{i}" type="capsule" size=".006 .015" pos="0 0 .11" rgba=".3 .6 .2 1" contype="0" conaffinity="0"/>')
            foods.append(f'<body name="foodb{i}" mocap="true" pos="0 0 -5">{g}</body>')
        conf = "".join(f'<body name="conf{i}" mocap="true" pos="0 0 -5"><geom name="confg{i}" type="box" size=".018 .018 .004" '
                       f'material="m_glow" contype="0" conaffinity="0"/></body>' for i in range(N_CONFETTI))
        if lay.places.get("C"):                               # T-maze cue: a flag post in the cue alcove (colour set in reset)
            c = lay.centre(*lay.places["C"])
            conf += (f'<body name="cue" pos="{c[0]:.3f} {c[1]:.3f} 0"><geom type="cylinder" size=".02 .25" pos="0 0 .25" '
                     f'material="m_bark" contype="0" conaffinity="0"/><geom name="cueg" type="box" size=".005 .14 .1" '
                     f'pos="0 .14 .38" rgba="1 0 0 1" contype="0" conaffinity="0"/><geom name="cueg2" type="sphere" size=".09" '
                     f'pos="0 0 .07" rgba="1 0 0 1" contype="0" conaffinity="0"/><geom name="cueg3" type="box" '
                     f'size=".07 .07 .17" pos="0 0 .17" euler="0 0 .785" rgba="1 0 0 1" contype="0" conaffinity="0" '
                     f'group="5"/></body>')
        conf += "".join(f'<body name="lamp{i}" mocap="true" pos="0 0 -5"><geom name="lampg{i}" type="sphere" size=".045" '
                        f'material="m_glow" contype="0" conaffinity="0"/></body>' for i in range(N_LAMPS))
        party = "".join(f'<light name="party{i}" pos="{0.35 * np.cos(i * 1.57):.3f} {0.35 * np.sin(i * 1.57):.3f} 0.6" '
                        f'dir="0 0 -1" diffuse="0 0 0" specular="0 0 0" castshadow="false" attenuation="1 0 0.8" cutoff="70"/>'
                        for i in range(N_PARTY))
        mats = "".join(f'<texture name="t_{k}" type="2d" file="{v}"/><material name="m_{k}" texture="t_{k}" '
                       f'texrepeat="{4 if k in ("dirt", "grass") else 1} {4 if k in ("dirt", "grass") else 1}" texuniform="{"true" if k in ("grass",) else "false"}"/>'
                       for k, v in tex.items())
        start = lay.centre(*(lay.places.get("H", (0, 0))))
        return f"""
<mujoco model="mouse_world">
  <compiler angle="radian" texturedir="{TEX_DIR.as_posix()}"/>
  <option timestep="{DT}" integrator="implicitfast"/>
  <visual>
    <global offwidth="640" offheight="640" fovy="90"/>
    <quality shadowsize="2048"/>
    <headlight ambient=".35 .35 .35" diffuse=".25 .25 .25" specular="0 0 0"/>
    <rgba haze=".75 .85 .95 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".45 .68 .95" rgb2=".92 .96 1" width="256" height="256"/>
    {mats}
    <texture name="t_birch" type="2d" builtin="checker" rgb1=".95 .95 .9" rgb2=".2 .2 .2" width="64" height="64" mark="random" random=".02"/>
    <material name="m_birch" texture="t_birch" texrepeat="1 6" rgba="1 1 1 1"/>
    <material name="m_glow" emission="1" rgba="1 1 1 1"/>
    <material name="m_fur" rgba=".62 .58 .56 1" specular=".1"/>
  </asset>
  <worldbody>
    <light name="sun" directional="true" pos="0 0 20" dir="-.35 -.25 -1" diffuse=".75 .72 .65" specular=".1 .1 .1" castshadow="true"/>
    <geom name="ground" type="plane" size="{W / 2 + 8:.2f} {H / 2 + 8:.2f} .1" pos="{W / 2:.2f} {H / 2:.2f} 0" material="m_grass" contype="2" conaffinity="2"/>
    {''.join(X.geoms)}
    {''.join(toys)}
    {''.join(foods)}
    {conf}
    <camera name="overview" pos="{W / 2:.2f} {H / 2 - 0.75 * 1.1 * max(W, H):.2f} {1.1 * max(W, H):.2f}" xyaxes="1 0 0 0 .8 .6"/>
    <body name="mouse" pos="{start[0]:.3f} {start[1]:.3f} .06">
      <joint name="mx" type="slide" axis="1 0 0" damping=".5"/>
      <joint name="my" type="slide" axis="0 1 0" damping=".5"/>
      <joint name="myaw" type="hinge" axis="0 0 1" damping=".002"/>
      <geom name="torso" type="ellipsoid" size=".1 .06 .05" material="m_fur" mass=".3" contype="1" conaffinity="1"/>
      <geom name="tail" type="capsule" fromto="-.09 0 -.01 -.3 0 -.04" size=".008" rgba=".9 .65 .65 1" contype="0" conaffinity="0" mass=".001"/>
      <camera name="ego" pos=".215 0 .045" xyaxes="0 -1 0 .12 0 1" fovy="90"/>
      <camera name="top" mode="trackcom" pos="0 0 2.2" xyaxes="1 0 0 0 1 0" fovy="60"/>
      <camera name="chase" mode="track" pos="-.7 0 .45" xyaxes="0 -1 0 .5 0 .85" fovy="70"/>
      {party}
      <body name="head" pos=".1 0 .015">
        <joint name="nod" type="hinge" axis="0 1 0" range="-.5 .6" damping=".001" armature=".0005"/>
        <geom name="headg" type="ellipsoid" size=".055 .04 .038" pos=".035 0 0" material="m_fur" mass=".02" contype="0" conaffinity="0"/>
        <geom name="nose" type="sphere" size=".012" pos=".09 0 0" rgba=".95 .5 .6 1" contype="0" conaffinity="0" mass=".001"/>
        <geom name="earL" type="cylinder" size=".03 .004" pos=".02 .035 .04" euler="1.2 0 0" rgba=".95 .7 .75 1" contype="0" conaffinity="0" mass=".001"/>
        <geom name="earR" type="cylinder" size=".03 .004" pos=".02 -.035 .04" euler="-1.2 0 0" rgba=".95 .7 .75 1" contype="0" conaffinity="0" mass=".001"/>
        <geom name="eyeL" type="sphere" size=".008" pos=".06 .022 .015" rgba="0 0 0 1" contype="0" conaffinity="0" mass=".001"/>
        <geom name="eyeR" type="sphere" size=".008" pos=".06 -.022 .015" rgba="0 0 0 1" contype="0" conaffinity="0" mass=".001"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="vx" joint="mx" kv="8"/>
    <velocity name="vy" joint="my" kv="8"/>
    <velocity name="vw" joint="myaw" kv=".05"/>
    <position name="nod" joint="nod" kp=".02"/>
  </actuator>
</mujoco>"""

    def _ids(self):
        m = self.model
        nid = lambda t, n: mujoco.mj_name2id(m, t, n)
        self.food_bodies = [nid(mujoco.mjtObj.mjOBJ_BODY, f"foodb{i}") for i in range(self.n_food)]
        self.food_mocap = [m.body_mocapid[b] for b in self.food_bodies]
        self.food_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.food_bodies]
        self.conf_mocap = [m.body_mocapid[nid(mujoco.mjtObj.mjOBJ_BODY, f"conf{i}")] for i in range(N_CONFETTI)]
        self.conf_geoms = [nid(mujoco.mjtObj.mjOBJ_GEOM, f"confg{i}") for i in range(N_CONFETTI)]
        self.party = [nid(mujoco.mjtObj.mjOBJ_LIGHT, f"party{i}") for i in range(N_PARTY)]
        self.lamp_mocap = [m.body_mocapid[nid(mujoco.mjtObj.mjOBJ_BODY, f"lamp{i}")] for i in range(N_LAMPS)]
        self.lamp_geoms = [nid(mujoco.mjtObj.mjOBJ_GEOM, f"lampg{i}") for i in range(N_LAMPS)]
        self.toy_bodies = [b for b in range(m.nbody) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""]
        self.toy_bodies = [b for b in self.toy_bodies if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("toy")]
        self.q_mouse = [m.jnt_qposadr[nid(mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ("mx", "my", "myaw")]
        self.v_mouse = [m.jnt_dofadr[nid(mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ("mx", "my", "myaw")]
        self.cams = {c: nid(mujoco.mjtObj.mjOBJ_CAMERA, c) for c in ("ego", "top", "chase", "overview")}
        self.mouse_body = nid(mujoco.mjtObj.mjOBJ_BODY, "mouse")

    # ------------------------------------------------------------------------------------------------ dynamics
    def free_cells(self):
        return [(x, y) for x in range(self.lay.w) for y in range(self.lay.h) if self.lay.neighbours(x, y)]

    def place_food(self, i, xy):
        self.data.mocap_pos[self.food_mocap[i]] = [xy[0], xy[1], 0.0]
        self.food_active[i] = True

    def hide_food(self, i):
        self.data.mocap_pos[self.food_mocap[i]] = [0, 0, -5]
        self.food_active[i] = False

    def set_cue(self, rgb, shape="ball"):
        """T-maze cue: colour of the flag and of the cue object, and its shape ('ball' or 'block'). DINOv2 is nearly
        colour-blind (trained with colour jitter), so the two cues must also differ in shape to be told apart."""
        g = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in ("cueg", "cueg2", "cueg3"):
            self.model.geom_rgba[g(n)] = [*rgb, 1]
        self.model.geom_group[g("cueg2")] = 0 if shape == "ball" else 5      # group 5 is not rendered
        self.model.geom_group[g("cueg3")] = 0 if shape == "block" else 5

    def reset(self, seed=None, start=None, yaw=None, food=None):
        """start: cell or None (random); food: list of cells / xy for the food, or None (random cells).
        T-maze: reset(start=lay.places['H'], food=[lay.places['A']]) puts one food at the end of arm A."""
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        cells = self.free_cells()
        if start is None:
            start = cells[rng.integers(len(cells))]
        p = self.lay.centre(*start) + rng.uniform(-0.15, 0.15, 2)
        d.qpos[self.q_mouse] = [p[0], p[1], rng.uniform(-np.pi, np.pi) if yaw is None else yaw]
        d.qpos[self.q_mouse[0]] -= m.body_pos[self.mouse_body][0]
        d.qpos[self.q_mouse[1]] -= m.body_pos[self.mouse_body][1]
        self.food_active = [False] * self.n_food
        for i in range(self.n_food):
            self.hide_food(i)
        targets = food if food is not None else [cells[j] for j in rng.choice(len(cells), self.n_food, replace=False)]
        for i, t in enumerate(targets[:self.n_food]):
            xy = np.asarray(t, float) if np.asarray(t).dtype.kind == "f" else self.lay.centre(*t) + rng.uniform(-0.2, 0.2, 2)
            self.place_food(i, xy)
        self.eat_t, self.eat_i, self.t = -1, -1, 0
        self._restore_look()
        mujoco.mj_forward(m, d)
        return self._obs()

    def mouse_xy(self):
        return self.data.xpos[self.mouse_body][:2].copy()

    def mouse_yaw(self):
        return float(self.data.qpos[self.q_mouse[2]])

    def nose_xy(self):
        yaw = self.mouse_yaw()
        return self.mouse_xy() + 0.18 * np.array([np.cos(yaw), np.sin(yaw)])

    def step(self, action):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, float), -1, 1)
        info = dict(food_eaten=False, eating=self.eat_t >= 0)
        if self.eat_t >= 0:                                    # eating: the mouse does not move
            v, w = 0.0, 0.0
            k = self.eat_t / EAT_STEPS
            d.ctrl[3] = 0.35 + 0.3 * np.sin(self.eat_t * 1.6)  # nibble
            fi = self.eat_i
            sc = max(0.15, 1 - k)
            for g in self.food_geoms:
                if m.geom_bodyid[g] == self.food_bodies[fi]:
                    m.geom_size[g] = self._base_food_size[self.food_geoms.index(g)] * sc
            self._celebrate(self.eat_t)
            self.eat_t += 1
            if self.eat_t >= EAT_STEPS:
                self.hide_food(fi)
                m.geom_size[self.food_geoms] = self._base_food_size
                self.eat_t, self.eat_i = -1, -1
                self._restore_look()
                d.ctrl[3] = 0
                info["eat_done"] = fi
        else:
            v, w = a[0] * MAX_V, a[1] * MAX_W
        yaw = self.mouse_yaw()
        d.ctrl[0], d.ctrl[1], d.ctrl[2] = v * np.cos(yaw), v * np.sin(yaw), w
        for _ in range(SUBSTEPS):
            yaw = self.mouse_yaw()                              # keep the push along the heading while turning
            d.ctrl[0], d.ctrl[1] = v * np.cos(yaw), v * np.sin(yaw)
            mujoco.mj_step(m, d)
        if self.eat_t < 0:                                      # start eating?
            nose = self.nose_xy()
            for i in range(self.n_food):
                if self.food_active[i] and np.linalg.norm(d.mocap_pos[self.food_mocap[i]][:2] - nose) < EAT_DIST:
                    self.eat_t, self.eat_i = 0, i
                    info["food_eaten"] = True
                    info["food_id"] = i
                    self._celebrate(0)
                    break
        self.t += 1
        info["eating"] = self.eat_t >= 0
        return self._obs(), info

    # --------------------------------------------------------------------------------------------- celebration
    def _celebrate(self, t):
        m, d = self.model, self.data
        k = t / EAT_STEPS
        hue = (t * 0.11) % 1.0
        for j, li in enumerate(self.party):
            r, g, b = colorsys.hsv_to_rgb((hue + j / N_PARTY) % 1, 1, 1)
            on = 1.0 if (t + j) % 4 < 3 else 0.3
            m.light_diffuse[li] = np.array([r, g, b]) * 2.5 * on
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1)
        pulse = 0.5 + 0.5 * np.sin(t * 0.9)
        m.mat_rgba[:] = self._base_mat_rgba * np.array([0.4 + 0.9 * r, 0.4 + 0.9 * g, 0.4 + 0.9 * b, 1])
        m.mat_emission[:] = self._base_mat_emi + 0.25 + 0.4 * pulse
        m.vis.headlight.diffuse[:] = np.array([r, g, b]) * (0.6 + 0.6 * pulse)      # the whole scene flashes colour
        m.vis.headlight.ambient[:] = np.array([r, g, b]) * 0.35 + 0.15
        c, yaw = self.mouse_xy(), self.mouse_yaw()
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        for i, mc in enumerate(self.lamp_mocap):                # a ring of glowing party lamps around the mouse
            ang = i * 2 * np.pi / N_LAMPS + t * 0.2
            d.mocap_pos[mc] = [c[0] + 0.55 * np.cos(ang), c[1] + 0.55 * np.sin(ang), 0.18 + 0.08 * np.sin(t * 0.7 + i)]
            on = 1.0 if (t // 2 + i) % 3 else 0.4
            m.geom_rgba[self.lamp_geoms[i]] = [*(np.array(colorsys.hsv_to_rgb((hue + i / N_LAMPS) % 1, 0.9, 1)) * on), 1]
        for i, mc in enumerate(self.conf_mocap):                # confetti swirl in front of and around the mouse
            ang = i * 2 * np.pi / N_CONFETTI + t * 0.35
            rad = 0.12 + 0.18 * ((i % 4) / 4) + 0.1 * k
            ctr = c + 0.25 * fwd
            d.mocap_pos[mc] = [ctr[0] + rad * np.cos(ang), ctr[1] + rad * np.sin(ang),
                               0.05 + 0.25 * (((i * 0.37) + t * 0.05) % 1.0)]
            d.mocap_quat[mc] = [np.cos(ang), np.sin(ang), 0.3, 0.1]
            d.mocap_quat[mc] /= np.linalg.norm(d.mocap_quat[mc])
            m.geom_rgba[self.conf_geoms[i]] = [*colorsys.hsv_to_rgb((hue + i / N_CONFETTI) % 1, 1, 1), 1]

    def _restore_look(self):
        m, d = self.model, self.data
        for li in self.party:
            m.light_diffuse[li] = 0
        m.mat_rgba[:] = self._base_mat_rgba
        m.mat_emission[:] = self._base_mat_emi
        for mc in self.conf_mocap + self.lamp_mocap:
            d.mocap_pos[mc] = [0, 0, -5]
        m.vis.headlight.diffuse[:] = self._base_head[0]
        m.vis.headlight.ambient[:] = self._base_head[1]

    # --------------------------------------------------------------------------------------------- observation
    def render(self, cam="ego", size=None):
        size = size or self.size
        if size not in self._renderers:
            self._renderers[size] = mujoco.Renderer(self.model, size, size)
        r = self._renderers[size]
        r.update_scene(self.data, camera=self.cams[cam], scene_option=self.scene_opt)
        return r.render().copy()

    def proprio(self):
        d, yaw = self.data, self.mouse_yaw()
        vx, vy, w = d.qvel[self.v_mouse]
        fwd = vx * np.cos(yaw) + vy * np.sin(yaw)
        side = -vx * np.sin(yaw) + vy * np.cos(yaw)
        return np.array([np.cos(yaw), np.sin(yaw), fwd / MAX_V, side / MAX_V, w / MAX_W,
                         float(d.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "nod")]])],
                        np.float32)

    def _obs(self):
        o = {v: self.render(v) for v in self.views}
        o.update(proprio=self.proprio(), xy=self.mouse_xy().astype(np.float32), yaw=np.float32(self.mouse_yaw()),
                 eating=np.float32(self.eat_t >= 0), eat_phase=np.float32(max(self.eat_t, 0) / EAT_STEPS))
        return o
