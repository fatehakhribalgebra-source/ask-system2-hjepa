# Copied from experiments/antmaze/recorder.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Replay recorder for AntMaze videos: camera view | whole-maze map with the ant's trail and the goal.

Moved here unchanged from the 18 Nov exploration runner (archive/proposal_v0_free_lunch/experiments/antmaze_explore.py)
so that record_l3_planner.py does not import the archived pattern-driven goal engine.
"""
from __future__ import annotations

import numpy as np


def loco_of(world):
    from stable_worldmodel.world import _find_env_method
    env = world.envs.unwrapped.envs[0]
    return _find_env_method(env, 'neutral_info_from_xy').__self__


class Recorder:
    def __init__(self, loco, scale=8):
        self.loco, self.scale = loco, scale
        self.frames, self.traj, self.goal_xy = [], [], []
        mm = np.asarray(loco.env.maze_map)
        self.mm = mm
        self.base = np.where(mm[..., None] == 1, 40, 230).astype(np.uint8).repeat(3, -1)

    def ij(self, xy):
        return np.asarray(self.loco.env.xy_to_ij(xy))

    def frame(self, pixels, xy, goal_xy=None, text=None):
        import cv2
        s = 32
        mp = cv2.resize(self.base, (self.mm.shape[1] * s, self.mm.shape[0] * s), interpolation=cv2.INTER_NEAREST)
        u = float(self.loco.env._maze_unit)
        ox, oy = float(self.loco.env._offset_x), float(self.loco.env._offset_y)
        to_px = lambda p: (int((p[0] + ox) / u * s + s / 2), int((p[1] + oy) / u * s + s / 2))
        self.traj.append(to_px(xy))
        for a, b in zip(self.traj[:-1], self.traj[1:]):
            cv2.line(mp, a, b, (0, 160, 0), 2)
        if goal_xy is not None:
            cv2.drawMarker(mp, to_px(goal_xy), (220, 0, 220), cv2.MARKER_STAR, 18, 2)
        cv2.circle(mp, to_px(xy), 7, (0, 0, 255), -1)
        cam = cv2.resize(pixels, (mp.shape[0], mp.shape[0]), interpolation=cv2.INTER_NEAREST)
        out = np.concatenate([cam, mp], axis=1)
        if text:
            cv2.putText(out, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        self.frames.append(out)

    def save(self, path):
        import imageio
        imageio.mimsave(path, self.frames, fps=20, macro_block_size=1)
