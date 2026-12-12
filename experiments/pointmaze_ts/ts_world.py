# Copied from experiments/pointmaze_ts/ts_world.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Shared access to the lab's released PointMaze-medium world model (temporal-straightening, DINOv2 ViT-S/14 +
global projector 1x384 + ViT predictor depth 6), on machine B.

    from experiments.pointmaze_ts.ts_world import World
    W = World()                      # model on GPU, eval mode, lab's train/val split (seed 42, 90 %)
    z = W.encode_states(states)      # (N, 384) visual latents of rendered states (x, y, vx, vy)
    W.env                            # MuJoCo-3 PointMaze (ask/envs/pointmaze_ts/maze_model_mj3.py)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TS = ROOT / "third_party" / "temporal-straightening"
for p in (str(ROOT), str(TS)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("TS_STATES_ONLY", "1")

import numpy as np
import torch
from omegaconf import OmegaConf

from ask.system2.safe_runtime import apply_limits

MODEL = "medium_cos1e-1_projglobal_dim384_hw1_sgTrue_lr1e-6"
CKPT_ROOT = ROOT / "data" / "ts_ckpts"
DATA = ROOT / "data" / "ts_data" / "point_maze_medium_states"


class World:
    def __init__(self, device="cuda", limits=True):
        if limits:
            apply_limits()
        cwd = os.getcwd()
        os.chdir(TS)  # their modules resolve some paths relative to the repo
        try:
            import gym
            import hydra
            import env  # noqa: F401  (registers point_maze_medium -> MuJoCo-3 port on Windows)
            from plan import load_model
            from preprocessor import Preprocessor

            self.cfg = OmegaConf.load(CKPT_ROOT / MODEL / "hydra.yaml")
            self.cfg.env.dataset.data_path = str(DATA)
            _, dsets = hydra.utils.call(self.cfg.env.dataset, num_hist=self.cfg.num_hist,
                                        num_pred=self.cfg.num_pred, frameskip=self.cfg.frameskip)
            self.train, self.val = dsets["train"], dsets["valid"]
            base = self.train.dataset  # the full PointMazeDataset
            self.pre = Preprocessor(action_mean=base.action_mean, action_std=base.action_std,
                                    state_mean=base.state_mean, state_std=base.state_std,
                                    proprio_mean=base.proprio_mean, proprio_std=base.proprio_std,
                                    transform=base.transform)
            self.device = torch.device(device)
            self.wm = load_model(CKPT_ROOT / MODEL / "checkpoints" / "model_latest.pth", self.cfg,
                                 self.cfg.num_action_repeat, device=self.device)
            self.wm.eval()
            self.env = gym.make("point_maze_medium").unwrapped
            self.env.prepare_for_render()
        finally:
            os.chdir(cwd)
        self.frameskip = int(self.cfg.frameskip)
        self.train_idx = np.asarray(self.train.indices)
        self.val_idx = np.asarray(self.val.indices)
        self.states_all = base.states.numpy()          # (4000, 100, 4), raw (not normalised)
        self.actions_raw = (base.actions * base.action_std + base.action_mean).numpy()

    # ------------------------------------------------------------------ rendering / encoding
    def render_states(self, states):
        """states (N, 4) -> uint8 frames (N, 224, 224, 3), rendered exactly as the planner's env does."""
        e = self.env
        out = np.empty((len(states), 224, 224, 3), np.uint8)
        for i, s in enumerate(states):
            e.set_state(np.asarray(s[:2], np.float64), np.asarray(s[2:4], np.float64))
            e.set_marker()
            out[i] = e._render_frame()
        return out

    @torch.no_grad()
    def encode_frames(self, frames, states, batch=128):
        """frames (N, H, W, 3) uint8 + states (N, 4) -> visual latents (N, 384) float32."""
        zs = []
        for i in range(0, len(frames), batch):
            obs = {"visual": frames[i:i + batch][:, None], "proprio": np.asarray(states[i:i + batch], np.float32)[:, None]}
            t = self.pre.transform_obs(obs)
            t = {k: v.to(self.device) for k, v in t.items()}
            z = self.wm.encode_obs(t)["visual"]  # (b, 1, patches=1, 384)
            zs.append(z.reshape(z.shape[0], -1).float().cpu().numpy())
        return np.concatenate(zs)

    def encode_states(self, states, batch=128):
        states = np.asarray(states)
        out = []
        for i in range(0, len(states), 1024):  # bounded RAM: 1024 frames = 150 MB
            fr = self.render_states(states[i:i + 1024])
            out.append(self.encode_frames(fr, states[i:i + 1024], batch))
        return np.concatenate(out)
