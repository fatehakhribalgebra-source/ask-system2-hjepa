"""The OGBench ant walking expert (directional SAC) driven by oracle BFS directions. Protocol 3.1, run sheet T2.

    expert = Expert(env, sigma=0.2, seed=0)            # loads $HJEPA_HOME/ogbench_experts/ant once
    res = walk_to(env, expert, goal_ij=(4, 1))         # walks until within ARRIVE_DIST of the goal cell centre

The actor input is the plain OGBench ant state without xy (qpos[2:] ++ qvel, 27 numbers) plus the unit direction
to the next BFS subgoal, exactly as H-JEPA's LocomazeExplorePolicy. Inside the goal cell the direction points at the
goal itself (OGBench's oracle subgoal is then the current cell, which would stall the ant short of the goal).
JAX must run on CPU without preallocation: start via tools/capped.py, which sets both.
"""
import json
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402

from envs.tmaze.tmaze_env import ARM_END_IJ, ij_to_xy  # noqa: E402

ARRIVE_DIST = 1.0          # m from the goal cell centre (= the eating distance)
FLIP_Z = 0.3               # torso z below this counts as flipped
RESTORE_EPOCH = 400000


def _install_shims():
    """Stand-ins for ml_collections and distrax, as in H-JEPA's antmaze_policy.py (the expert needs neither)."""
    if "ml_collections" not in sys.modules:
        class ConfigDict(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__
        m = types.ModuleType("ml_collections")
        m.ConfigDict = ConfigDict
        m.config_dict = types.SimpleNamespace(placeholder=lambda _: None)
        sys.modules["ml_collections"] = m
    if "distrax" not in sys.modules:
        import jax
        import jax.numpy as jnp

        class MultivariateNormalDiag:
            def __init__(self, loc, scale_diag):
                self.loc, self.scale_diag = loc, scale_diag

            def sample(self, seed=None):
                return self.loc + jax.random.normal(seed, self.loc.shape) * self.scale_diag

            def mode(self):
                return self.loc

        class Tanh:
            def forward(self, v):
                return jnp.tanh(v)

        class Block:
            def __init__(self, bijector, ndims=1):
                self.bijector, self.ndims = bijector, ndims

            def forward(self, v):
                return self.bijector.forward(v)

        class Transformed:
            def __init__(self, distribution, bijector):
                self.distribution, self.bijector = distribution, bijector

            def sample(self, seed=None):
                return self.bijector.forward(self.distribution.sample(seed=seed))

            def mode(self):
                return self.bijector.forward(self.distribution.mode())

        m = types.ModuleType("distrax")
        m.MultivariateNormalDiag, m.Tanh, m.Block, m.Transformed = MultivariateNormalDiag, Tanh, Block, Transformed
        m.Categorical = type("Categorical", (), {"__init__": lambda self, logits: None})
        sys.modules["distrax"] = m


def default_restore_path():
    home = os.environ.get("HJEPA_HOME")
    if not home:
        raise RuntimeError("HJEPA_HOME is not set (the expert lives in $HJEPA_HOME/ogbench_experts/ant)")
    return str(Path(home) / "ogbench_experts" / "ant")


class Expert:
    def __init__(self, env, sigma=0.2, seed=0, restore_path=None):
        _install_shims()
        from envs.tmaze.sac_expert import SACAgent, restore_agent, supply_rng

        restore_path = restore_path or default_restore_path()
        with open(Path(restore_path) / "flags.json") as f:
            cfg = json.load(f)["agent"]
        state = np.asarray(env.get_ob(ob_type="states"))
        ex_ob = np.zeros(len(state) - 2 + 2, dtype=state.dtype)
        agent = SACAgent.create(seed, ex_ob, env.action_space.sample(), cfg)
        agent = restore_agent(agent, restore_path, RESTORE_EPOCH)
        self._actor = supply_rng(agent.sample_actions, rng=agent.rng)
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    def set_seed(self, seed):
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def direction(env, goal_xy):
        xy = env.get_xy()
        goal_xy = np.asarray(goal_xy, dtype=float)
        if env.xy_to_ij(xy) == env.xy_to_ij(goal_xy):
            target = goal_xy
        else:
            target, _ = env.get_oracle_subgoal(xy, goal_xy)
        d = np.asarray(target) - xy
        return (d / (np.linalg.norm(d) + 1e-6)).astype(np.float32)

    def act(self, env, goal_xy, sigma=None):
        sigma = self.sigma if sigma is None else sigma
        direction = self.direction(env, goal_xy)
        state = np.asarray(env.get_ob(ob_type="states"))
        agent_ob = np.concatenate([state[2:], direction])
        a = np.array(self._actor(agent_ob, temperature=0), dtype=np.float32, copy=True)
        a += self.rng.normal(0.0, sigma, a.shape).astype(np.float32)
        return np.clip(a, -1.0, 1.0)


def walk_to(env, expert, goal_ij=None, goal_xy=None, sigma=None, max_steps=300, on_step=None,
            arrive_dist=ARRIVE_DIST):
    """Walk to a cell centre (or an xy). Stops on arrival (within arrive_dist), a flip, termination, or max_steps.
    on_step(ob, info) is called after every env step (e.g. to write the step to a dataset)."""
    goal_xy = np.asarray(ij_to_xy(goal_ij) if goal_xy is None else goal_xy, dtype=float)
    min_z, steps, terminated, info = float(env.data.qpos[2]), 0, False, {}
    while steps < max_steps:
        ob, _, terminated, truncated, info = env.step(expert.act(env, goal_xy, sigma))
        steps += 1
        min_z = min(min_z, float(env.data.qpos[2]))
        if on_step is not None:
            on_step(ob, info)
        dist = float(np.linalg.norm(env.get_xy() - goal_xy))
        if dist < arrive_dist or min_z < FLIP_Z or terminated:
            break
    dist = float(np.linalg.norm(env.get_xy() - goal_xy))
    return dict(arrived=dist < arrive_dist, steps=steps, final_dist=dist, min_z=min_z,
                flipped=min_z < FLIP_Z, terminated=bool(terminated), info=info)


ARM_GOALS = {arm: ARM_END_IJ[arm] for arm in ARM_END_IJ}
