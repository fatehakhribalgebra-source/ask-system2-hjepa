# PointMaze-medium on the lab's released ~40M model (machine B, 2 Dec 2026)

Model: `medium_cos1e-1_projglobal_dim384_hw1_sgTrue_lr1e-6` (temporal-straightening reproduced checkpoints,
2026-09-10): DINOv2 ViT-S/14 (patch) + global projector 1x384, straightening cos 1e-1, ViT predictor depth 6.
Env: MuJoCo-3 port of their PointMaze (`system2/ts_compat/maze_model_mj3.py`), checked against the lab's own
renders (`check_render.json`: 2.2/255 mean abs error vs 43.5 for the wrong orientation) and dynamics
(`check_dynamics.json`: one-step position error 6e-8; median drift 0.025 after 25 steps).

## Step 1: reproduce one planning number (goal_source = dset, goal_H = 25, 50 tasks per seed)

| Planner | seed 100 | seed 101 | seed 102 | mean +- std | lab (UPDATES.md) |
|---|---|---|---|---|---|
| open-loop GD (`plan_gd`) | 14 | 20 | 22 | 18.7 +- 3.4 | 24.0 +- 3.3 |
| MPC-GD (`plan_gd_mpc`) | 94 | (running) | (running) | | 95.3 +- 0.9 |

One seed of 50 tasks has a standard error of ~5.7 points (GD), so GD is within noise of the lab's value.
Runs: `ts_plan_gd*_s*_n50_v2/` (logs.json, plan_targets.pkl). The first attempt (`*_n50` without `_v2`) was killed
by the watchdog in the 17:45 incident and does not count.
