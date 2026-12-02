"""Replay dataset actions in the MuJoCo-3 port and compare with the recorded (mujoco-py) states.
python experiments/pointmaze_ts/check_dynamics.py -> results/pointmaze_ts/check_dynamics.json"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TS = ROOT / "third_party" / "temporal-straightening"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(TS))
os.chdir(TS)
import gym
import numpy as np
import torch

import env  # noqa: F401

DATA = ROOT / "data" / "ts_data" / "point_maze_medium_states"
S = torch.load(DATA / "states.pth").float().numpy()
A = torch.load(DATA / "actions.pth").float().numpy()
print("actions", A.shape, "range", A.min().round(3), A.max().round(3))
e = gym.make("point_maze_medium").unwrapped
e.return_value = "state"
errs_1, errs_25, errs_end = [], [], []
for ep in range(0, 4000, 40):  # 100 episodes
    e.seed(0); e.set_init_state(S[ep, 0]); e.reset()
    pos = []
    for t in range(99):
        o, *_ = e.step(A[ep, t])
        pos.append(o["proprio"][:2])
    pos = np.array(pos)
    d = np.linalg.norm(pos - S[ep, 1:100, :2], axis=1)
    errs_1.append(d[0]); errs_25.append(d[24]); errs_end.append(d[-1])
r = {"one_step_pos_err_median": float(np.median(errs_1)), "pos_err_after_25_median": float(np.median(errs_25)),
     "pos_err_after_25_p90": float(np.percentile(errs_25, 90)), "pos_err_after_99_median": float(np.median(errs_end)),
     "success_radius": 0.5, "episodes": len(errs_1)}
print(r)
(ROOT / "results" / "pointmaze_ts" / "check_dynamics.json").write_text(json.dumps(r, indent=1))
