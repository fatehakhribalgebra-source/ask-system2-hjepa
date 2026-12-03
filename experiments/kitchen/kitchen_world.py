"""Kitchen simulator + demonstrations, shared by the goal-reaching experiments (3 Dec 2026).

Gymnasium-Robotics FrankaKitchen-v1 (12.5 Hz: one env step = 0.08 s, 9 joint-velocity actions in [-1, 1]).
State = observation (59): robot qpos 9 | robot qvel 9 | object qpos 21 | object qvel 20.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MINARI_DATASETS_PATH", str(ROOT / "data" / "minari"))
os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from PIL import Image
from gymnasium_robotics.envs.franka_kitchen.kitchen_env import BONUS_THRESH, OBS_ELEMENT_GOALS, OBS_ELEMENT_INDICES

gym.register_envs(gymnasium_robotics)
TASKS = {k: (np.asarray(OBS_ELEMENT_INDICES[k]) + 9, np.asarray(OBS_ELEMENT_GOALS[k], float)) for k in OBS_ELEMENT_GOALS}   # indices into the 59-d obs


def done_tasks(obs):
    """obs (..., 59) -> {task: bool (...)}: the env's own test, |object qpos - its goal| < 0.3."""
    return {k: np.linalg.norm(np.asarray(obs)[..., i] - g, axis=-1) < BONUS_THRESH for k, (i, g) in TASKS.items()}


def load_demos(names=("D4RL/kitchen/mixed-v2",)):
    """list of (obs (T+1, 59), act (T, 9)) float32"""
    import minari
    return [(np.asarray(e.observations["observation"], np.float32), np.asarray(e.actions, np.float32))
            for n in names for e in minari.load_dataset(n).iterate_episodes()]


def combo_split(M, n_dev=4, n_test=4, seed=0):
    """New combinations: whole SETS of objects kept out of training (every set is shown in one fixed order in the demonstrations).
    -> per episode "base" | "newdev" | "newtest" | "short", and the chosen sets. Every "A, then B" of the held-out sets still
    occurs in the base episodes. The object labels are only used here, to define the test."""
    ep, obs = M["ep"], M["obs"]; d = done_tasks(obs); n = len(M["split"]); order = [()] * n
    for e in range(n):
        r = np.flatnonzero(ep == e); f = {k: int(d[k][r].argmax()) for k in TASKS if d[k][r].any() and not d[k][r[0]]}
        order[e] = tuple(sorted(f, key=f.get))
    full = sorted({o for e, o in enumerate(order) if len(o) == 4 and sum(p == o for p in order) >= 10}); rng = np.random.default_rng(seed)
    pairs = lambda os: {(o[i], o[i + 1]) for o in os for i in range(len(o) - 1)} | {("start", o[0]) for o in os}
    while True:
        p = rng.permutation(len(full)); D, T = ([full[i] for i in p[a:b]] for a, b in ((0, n_dev), (n_dev, n_dev + n_test)))
        rest = [o for o in full if o not in D and o not in T]
        if pairs(D + T) <= pairs(rest):
            break
    held = {frozenset(o): "newdev" for o in D} | {frozenset(o): "newtest" for o in T}
    tag = np.array([held.get(frozenset(o), "base") if M["split"][e] != "short" else "short" for e, o in enumerate(order)])
    return tag, D, T


class Kitchen:
    def __init__(self, size=224, render=True):
        # no early end and no clock: the caller decides
        self.env = gym.make("FrankaKitchen-v1", render_mode="rgb_array" if render else None, width=size, height=size, max_episode_steps=10 ** 9,
                            terminate_on_tasks_completed=False, remove_task_when_completed=False)
        self.env.reset(seed=0)
        self.u = self.env.unwrapped

    def set(self, obs):
        o = np.asarray(obs, np.float64)
        self.u.robot_env.set_state(np.concatenate([o[0:9], o[18:39]]), np.concatenate([o[9:18], o[39:59]]))
        self.u.robot_env._last_robot_qpos = o[:9].copy()            # the controller adds velocity * dt to the LAST OBSERVED joints
        return self.obs()

    def obs(self):
        """the exact simulator state, without the observation noise"""
        d = self.u.robot_env.data
        return np.concatenate([d.qpos[:9], d.qvel[:9], d.qpos[9:], d.qvel[9:]]).astype(np.float32)

    def step(self, a):
        self.env.step(np.clip(np.asarray(a, np.float64), -1, 1))
        return self.obs()

    def frame(self):
        """camera image, compressed as the stored training frames (render_dataset.py: JPEG, quality 95). Without it DINOv2's
        latent is off by 41, more than one env step of motion (34); with it by 1.7 (3 Dec)."""
        b = io.BytesIO(); Image.fromarray(self.u.render()).save(b, format="JPEG", quality=95)
        return np.asarray(Image.open(b))
