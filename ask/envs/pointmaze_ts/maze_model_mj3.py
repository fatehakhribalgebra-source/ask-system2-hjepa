# Copied from system2/ts_compat/maze_model_mj3.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""PointMaze (d4rl maze2d) on the `mujoco` 3.x bindings, a drop-in for
temporal-straightening's env/pointmaze/maze_model.py, which needs mujoco-py + MuJoCo 210 + d4rl (Linux).

Same XML (built by their dynamic_mjc, minus `compiler coordinate=`, removed in MuJoCo 2.3), same physics
(timestep 0.01, Euler, frame_skip 5, velocity clip +-5), same API as their MazeEnv.

Rendering reproduces mujoco-py's `sim.render(224, 224)` path used to make their data:
  - the offscreen context is created on the first render, inside prepare_for_render(), with the particle at
    init_state [1.0856, 1.9746]; mujoco-py's _init_camera then sets a FREE camera with
    lookat = median(geom_xpos) per axis and distance = model.stat.extent;
  - prepare_for_render() then sets azimuth 90, elevation -90 (top-down);
  - mujoco-py returns glReadPixels rows bottom-up, unflipped -> we flip vertically (FLIP_VERTICAL).
Validated against the released world model (see experiments/pointmaze_ts/check_render.py).

All instances in a process share one MjModel and one mujoco.Renderer (one GL context): on Windows a second
GL context in the same process can render black frames.
"""
from __future__ import annotations

import os
import sys

import gym
import mujoco
import numpy as np

_TS = os.environ.get("TS_REPO", os.path.join(os.path.dirname(__file__), "..", "..", "..", "third_party", "temporal-straightening"))
if _TS not in sys.path:
    sys.path.insert(0, _TS)
from env.pointmaze.dynamic_mjc import MJCModel  # noqa: E402  (pure python, no mujoco-py)

FLIP_VERTICAL = os.environ.get("TS_MAZE_FLIP", "1") == "1"

WALL, EMPTY, GOAL = 10, 11, 12


def parse_maze(maze_str):
    lines = maze_str.strip().split('\\')
    width, height = len(lines), len(lines[0])
    maze_arr = np.zeros((width, height), dtype=np.int32)
    for w in range(width):
        for h in range(height):
            tile = lines[w][h]
            if tile == '#':
                maze_arr[w][h] = WALL
            elif tile == 'G':
                maze_arr[w][h] = GOAL
            elif tile in (' ', 'O', '0'):
                maze_arr[w][h] = EMPTY
            else:
                raise ValueError('Unknown tile type: %s' % tile)
    return maze_arr


def point_maze(maze_str):
    """Identical to theirs except compiler.coordinate (always 'local' in MuJoCo >= 2.3)."""
    maze_arr = parse_maze(maze_str)
    mjcmodel = MJCModel('point_maze')
    mjcmodel.root.compiler(inertiafromgeom="true", angle="radian")
    mjcmodel.root.option(timestep="0.01", gravity="0 0 0", iterations="20", integrator="Euler")
    default = mjcmodel.root.default()
    default.joint(damping=1, limited='false')
    default.geom(friction=".5 .1 .1", density="1000", margin="0.002", condim="1", contype="2", conaffinity="1")
    asset = mjcmodel.root.asset()
    asset.texture(type="2d", name="groundplane", builtin="checker", rgb1="0.2 0.3 0.4", rgb2="0.1 0.2 0.3", width=100, height=100)
    asset.texture(name="skybox", type="skybox", builtin="gradient", rgb1=".4 .6 .8", rgb2="0 0 0",
                  width="800", height="800", mark="random", markrgb="1 1 1")
    asset.material(name="groundplane", texture="groundplane", texrepeat="20 20")
    asset.material(name="wall", rgba=".7 .5 .3 1")
    asset.material(name="target", rgba=".6 .3 .3 1")
    visual = mjcmodel.root.visual()
    visual.headlight(ambient=".4 .4 .4", diffuse=".8 .8 .8", specular="0.1 0.1 0.1")
    visual.map(znear=.01)
    visual.quality(shadowsize=2048)
    worldbody = mjcmodel.root.worldbody()
    worldbody.geom(name='ground', size="40 40 0.25", pos="0 0 -0.1", type="plane", contype=1, conaffinity=0, material="groundplane")
    particle = worldbody.body(name='particle', pos=[1.2, 1.2, 0])
    particle.geom(name='particle_geom', type='sphere', size=0.1, rgba='0.0 0.0 1.0 0.0', contype=1)
    particle.site(name='particle_site', pos=[0.0, 0.0, 0], size=0.2, rgba='0.3 0.6 0.3 1')
    particle.joint(name='ball_x', type='slide', pos=[0, 0, 0], axis=[1, 0, 0])
    particle.joint(name='ball_y', type='slide', pos=[0, 0, 0], axis=[0, 1, 0])
    worldbody.site(name='target_site', pos=[0.0, 0.0, 0], size=0.2, material='target')
    width, height = maze_arr.shape
    for w in range(width):
        for h in range(height):
            if maze_arr[w, h] == WALL:
                worldbody.geom(conaffinity=1, type='box', name='wall_%d_%d' % (w, h), material='wall',
                               pos=[w + 1.0, h + 1.0, 0], size=[0.5, 0.5, 0.2])
    actuator = mjcmodel.root.actuator()
    actuator.motor(joint="ball_x", ctrlrange=[-1.0, 1.0], ctrllimited=True, gear=100)
    actuator.motor(joint="ball_y", ctrlrange=[-1.0, 1.0], ctrllimited=True, gear=100)
    return mjcmodel


def _xml(maze_spec) -> str:
    import io
    buf = io.StringIO()
    point_maze(maze_spec).root.write(buf)
    return buf.getvalue()


LARGE_MAZE = "############\\#OOOO#OOOOO#\\#O##O#O#O#O#\\#OOOOOO#OOO#\\#O####O###O#\\#OO#O#OOOOO#\\##O#O#O#O###\\#OO#OOO#OGO#\\############"
LARGE_MAZE_EVAL = "############\\#OO#OOO#OGO#\\##O###O#O#O#\\#OO#O#OOOOO#\\#O##O#OO##O#\\#OOOOOO#OOO#\\#O##O#O#O###\\#OOOO#OOOOO#\\############"
MEDIUM_MAZE = '########\\#OO##OO#\\#OO#OOO#\\##OOO###\\#OO#OOO#\\#O#OO#O#\\#OOO#OG#\\########'
ORIGINAL_MEDIUM = MEDIUM_MAZE
MEDIUM_MAZE = os.environ.get("TS_MAZE_MEDIUM", MEDIUM_MAZE)   # changed mazes: experiments/pointmaze_ts/mazes.py
MEDIUM_MAZE_EVAL = '########\\#OOOOOG#\\#O#O##O#\\#OOOO#O#\\###OO###\\#OOOOOO#\\#OO##OO#\\########'
SMALL_MAZE = "######\\#OOOO#\\#O##O#\\#OOOO#\\######"
U_MAZE = "#####\\#GOO#\\###O#\\#OOO#\\#####"
U_MAZE_EVAL = "#####\\#OOG#\\#O###\\#OOO#\\#####"
OPEN = "#######\\#OOOOO#\\#OOGOO#\\#OOOOO#\\#######"

STATE_RANGES = np.array([
    [0.39318362, 3.2198412], [0.62660956, 3.2187355], [-5.2262554, 5.2262554],
    [-5.2262554, 5.2262554], [0.90001136, 3.0999563], [0.9000267, 3.0999668]])
OFF_TARGET = np.array([10, 10])
RENDER_INIT_STATE = np.array([1.0856, 1.9746, 0.0098, 0.0217])

_MODELS: dict = {}     # maze_spec -> MjModel (shared)
_RENDERERS: dict = {}  # (maze_spec, H, W) -> (Renderer, MjvCamera)


def _shared_model(maze_spec):
    if maze_spec not in _MODELS:
        _MODELS[maze_spec] = mujoco.MjModel.from_xml_string(_xml(maze_spec))
    return _MODELS[maze_spec]


class _Sim:
    """The bits of mujoco-py's MjSim that their code touches (sim.data.qpos/qvel, sim.reset)."""

    def __init__(self, model, data):
        self.model, self.data = model, data

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)

    def forward(self):
        mujoco.mj_forward(self.model, self.data)


class MazeEnv(gym.Env):
    metadata = {"render.modes": ["rgb_array"]}

    def __init__(self, maze_spec=U_MAZE, reward_type='dense', reset_target=True, return_value='state',
                 with_target=False, **kwargs):
        for k in ("dataset_url", "ref_max_score", "ref_min_score", "deprecated"):
            kwargs.pop(k, None)
        self.with_target = with_target
        self.reset_target = reset_target
        self.str_maze_spec = maze_spec
        self.maze_arr = parse_maze(maze_spec)
        self.reward_type = reward_type
        self.reset_locations = sorted(zip(*np.where(self.maze_arr == EMPTY)))
        self._target = np.array([0.0, 0.0])
        self.return_value = return_value

        self.model = _shared_model(maze_spec)
        self.data = mujoco.MjData(self.model)
        self.sim = _Sim(self.model, self.data)
        self.frame_skip = 5
        mujoco.mj_forward(self.model, self.data)
        self.init_qpos = self.data.qpos.ravel().copy()
        self.init_qvel = self.data.qvel.ravel().copy()
        self._target_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'target_site')
        self._cam_lookat = None  # set on the first render, as mujoco-py does

        lo, hi = self.model.actuator_ctrlrange.copy().astype(np.float32).T
        self.action_space = gym.spaces.Box(low=lo, high=hi, dtype=np.float32)
        if return_value == 'obs':
            self.observation_space = gym.spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.uint8)
        else:
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float64)

        self.goal_locations = list(zip(*np.where(self.maze_arr == GOAL)))
        if len(self.goal_locations) == 1:
            self.set_target(self.goal_locations[0])
        elif len(self.goal_locations) > 1:
            raise ValueError("More than 1 goal specified!")
        else:
            self.set_target(np.array(self.reset_locations[0]).astype(np.float64))
        self.empty_and_goal_locations = self.reset_locations + self.goal_locations
        self.seed()
        self.reset_to_state = None

    # --- mujoco_env.MujocoEnv equivalents -------------------------------------------------------
    def set_state(self, qpos, qvel):
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    def do_simulation(self, ctrl, n_frames):
        self.data.ctrl[:] = ctrl
        for _ in range(n_frames):
            mujoco.mj_step(self.model, self.data)

    # --- their MazeEnv ----------------------------------------------------------------------------
    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        self.clip_velocity()
        self.do_simulation(action, self.frame_skip)
        self.set_marker()
        state = self._get_obs()["proprio"]
        state = np.concatenate([state, self._target]) if self.with_target else state
        if self.reward_type == 'sparse':
            reward = 1.0 if np.linalg.norm(state[0:2] - self._target) <= 0.5 else 0.0
        else:
            reward = np.exp(-np.linalg.norm(state[0:2] - self._target))
        if self.return_value == 'obs':
            ob = {"visual": self._render_frame(), "proprio": state}
        else:
            ob = {"visual": state, "proprio": state}
        info = {'state': state, 'target': self._target, 'obs': ob if self.return_value == 'obs' else None,
                'pos_agent': state[:2]}
        return ob, reward, False, info

    def _get_obs(self):
        s = np.concatenate([self.data.qpos, self.data.qvel]).ravel().astype(np.float32)
        return {"visual": s, "proprio": s.copy()}

    def get_target(self):
        return self._target

    def set_target(self, target_location=None):
        if target_location is None:
            idx = self.np_random.choice(len(self.empty_and_goal_locations))
            loc = np.array(self.empty_and_goal_locations[idx]).astype(np.float64)
            target_location = loc + self.np_random.uniform(low=-.1, high=.1, size=self.model.nq)
        self._target = target_location

    def set_marker(self):
        if not self.with_target:
            self.set_target(OFF_TARGET)
        self.data.site_xpos[self._target_sid] = np.array([self._target[0] + 1, self._target[1] + 1, 0.0])

    def clip_velocity(self):
        self.set_state(self.data.qpos.copy(), np.clip(self.data.qvel, -5.0, 5.0))

    def reset_to_location(self, location):
        self.sim.reset()
        qpos = np.array(location, dtype=np.float64) + self.np_random.uniform(low=-.1, high=.1, size=self.model.nq)
        qvel = self.init_qvel + self.np_random.standard_normal(self.model.nv) * .1
        self.set_state(qpos, qvel)
        return self._get_obs()

    def set_init_state(self, init_state):
        self.reset_to_state = init_state
        self.set_target(init_state[-2:] if init_state is not None else None)
        self.set_marker()

    def reset(self):
        self.sim.reset()
        self.set_init_state(self.reset_to_state)
        state = self.reset_to_state
        if state is None:
            rs = self.random_state
            state = np.array([rs.uniform(low=STATE_RANGES[i][0], high=STATE_RANGES[i][1]) for i in range(6)])
        self.set_state(state[:2], state[2:4])
        self.set_marker()
        obs = self._get_obs()
        if self.return_value == 'obs':
            obs["visual"] = self._render_frame()
        state = state[:4] if self.with_target else state
        return obs, state

    # --- rendering ----------------------------------------------------------------------------------
    def _renderer(self, h=224, w=224):
        key = (self.str_maze_spec, h, w)
        if key not in _RENDERERS:
            r = mujoco.Renderer(self.model, height=h, width=w)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.fixedcamid = -1
            _RENDERERS[key] = (r, cam)
        return _RENDERERS[key]

    def _init_camera_like_mujoco_py(self):
        # mujoco-py MjRenderContext._init_camera: lookat = median(geom_xpos), distance = stat.extent;
        # mjv_defaultCamera gives azimuth 90 / elevation -45 for that first frame.
        self._cam_lookat = np.median(self.data.geom_xpos, axis=0).copy()
        if self.str_maze_spec == MEDIUM_MAZE != ORIGINAL_MEDIUM:       # changed maze: the camera must not move with it
            m = _shared_model(ORIGINAL_MEDIUM); d = mujoco.MjData(m); d.qpos[:] = self.data.qpos; mujoco.mj_forward(m, d)
            self._cam_lookat = np.median(d.geom_xpos, axis=0).copy()

    def _render(self, azimuth, elevation, h=224, w=224):
        r, cam = self._renderer(h, w)
        if self._cam_lookat is None:
            self._init_camera_like_mujoco_py()
        cam.lookat[:] = self._cam_lookat
        cam.distance = self.model.stat.extent
        cam.azimuth, cam.elevation = azimuth, elevation
        r.update_scene(self.data, camera=cam)
        img = r.render()
        return np.ascontiguousarray(img[::-1]) if FLIP_VERTICAL else img.copy()

    def _render_frame(self):
        return self._render(90.0, -90.0)

    def render(self, mode="rgb_array"):
        return self._render_frame()

    def seed(self, seed=None):
        if seed is None:
            seed = np.random.randint(0, 25536)
        self._seed = seed
        self.np_random = np.random.default_rng(seed)
        self.random_state = np.random.RandomState(seed)
        return [seed]

    def prepare_for_render(self):
        self.return_value = 'obs'
        self.set_state(RENDER_INIT_STATE[:2], RENDER_INIT_STATE[2:])
        if self._cam_lookat is None:
            self._init_camera_like_mujoco_py()
        img = self._render(90.0, -45.0)
        img1 = self._render(90.0, -90.0)
        return img, img1

    def close(self):
        pass
