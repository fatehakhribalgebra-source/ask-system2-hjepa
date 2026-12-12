<!-- Copied from docs/notes/2026-12-02_machine_B_handoff.md @ machine-b-2026-12-02 b8ab425 (old repo fatehakhribalgebra-source/ask-system2-hjepa). -->
# Machine B handoff, 2 Dec 2026 evening (machine is wiped after this session)

Branch `machine-b-2026-12-02`. Everything below is pushed; nothing needed lives only on the machine.
Day log with setup details: `docs/notes/2026-12-02_machine_B_log.md`. Results: `results/pointmaze_ts/README.md`.

## Done
1. **Safety tooling** (`scripts/runs_2026-12-02/`): `run_safe.ps1` (WMI-detached, BelowNormal, 2 cores free, start
   gate RAM <= 70 % / GPU <= 50 %, watchdog attached), `watchdog.ps1` (RAM kill 92 %, GPU mem kill 95 % x3, 2 s polling
   under pressure, Win32 RAM read), `autopush.ps1`, `run_queue.ps1` (restartable, process handles), Python limits
   `system2/safe_runtime.py`. Incident 17:45: four full-size evals at once -> VRAM spilled into RAM (99 %), watchdog
   killed them; fixes above. Lesson: smoke-test at the FULL job size, and run GPU jobs through a queue.
2. **Step 1 reproduced** (lab's ~40M model, `medium_cos1e-1_projglobal_dim384_hw1_sgTrue_lr1e-6`, PointMaze medium,
   goal_source dset, 50 tasks x seeds 100/101/102): MPC-GD **94.0 +- 1.6** (lab 95.3 +- 0.9); open-loop GD
   **18.7 +- 3.4** (lab 24.0 +- 3.3, within noise). PointMaze ported to MuJoCo 3 (`system2/ts_compat/maze_model_mj3.py`),
   validated against the lab's own renders and dynamics.
3. **Step 2 started**: Place-Graph v2 (`system2/place_graph.py`, every change A-F + regions a switch), eval harness
   `experiments/pointmaze_ts/eval_s2.py` (reflex = lab's MPC-GD unchanged, System 2 hands it the real exemplar of the
   next place). Long-range dev tasks (random cells, lab's `sample_random_init_goal_states`), budget 60 model steps.
   Dev seed 42 (50 tasks; seed 43 not run yet): MPC-GD alone 50 %, v1 (PaperRGM K=64) 56 %, place graph with v1
   rules (K=256) 64 %, +B 66 %, +A (Dijkstra) 76 %, +C (BMR merge, K*=192) 82 %. D, regions, F not run yet.
   Table: `results/pointmaze_ts/s2/summary_dev.md`.
4. **Step 3 levels trained** (`experiments/pointmaze_ts/train_levels.py`) on the frozen 40M latent: fast SVReg head
   (rho 0.81) and slow Slow-SVReg head over 4 model steps (rho 0.60); frozen latent rho 0.28; all keep xy (R^2 0.998).
   Weights (fp16, 24 MB each): `checkpoints/ts_levels/{fast_K1,slow_K4}_D384_lam30.pt` (eval_s2 loads them directly).

## Not finished (lost with the machine, re-run)
- Dev ladder: everything in `scripts/runs_2026-12-02/jobs_dev_ladder.txt` whose result json is missing
  (run_queue skips done ones). ~14 min per job alone.
- Then the ladder decision (`summarize_s2.py --seeds 42 43`): a dropped rung means later cumulative rungs must be
  re-run without it. Test seeds 100/101/102 once, on the frozen design.
- Step 3 evals: `eval_s2.py --s2 <best> --map-level slow_K4_D384_lam30` (System 2 ticks every 4 model steps on the
  slow level; fast level = lab MPC-GD reaches the subgoal) and `--map-level fast_K1_D384_lam30`. Option still to build:
  reflex GD on the fast head's own predictor instead of the lab predictor.

## Resume on a fresh Windows machine (~40 min + downloads)
1. Portable Git + gh to `%USERPROFILE%\Tools` (not `%LOCALAPPDATA%`), user PATH, `git config --global core.longpaths true`,
   `gh auth login`, `gh auth setup-git`; clone, `git switch machine-b-2026-12-02`; set repo user.name/email.
2. Miniforge to `Tools\miniforge3` (silent: `/S /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /D=...`),
   `conda create -n hjepa --override-channels -c conda-forge python=3.11.13`, H-JEPA clone @97054ec + patch (RESTORE.md),
   `pip install -e ".[train,env]" --extra-index-url https://download.pytorch.org/whl/cu128` (torch wheel 3.05 GB).
   If pip fails with Permission denied on joblib's `test/data/*.pkl.xz`: repack the joblib wheel without
   `joblib/test/data/` and install it first (log has the script). Then `pip install gym==0.23.1 accelerate`.
3. Third-party: `scripts/runs_2026-12-02/patches/README.md` (temporal-straightening @2c3c766 + our patch).
4. Data (Google Drive, sizes checked; ask the user first): checkpoint folder `16xu6O9TISuhZJFxbOfH0OEFV9Twb_eFh`
   (528.6 MB) -> `data/ts_ckpts/medium_cos1e-1_projglobal_dim384_hw1_sgTrue_lr1e-6/`; states zip
   `1GjOsWUnCSa84ybti17aruMoUFR7DA_tG` (13.3 MB) -> `data/ts_data/point_maze_medium_states/` (gdown).
5. `python experiments/pointmaze_ts/encode_split.py --split train` (~3 min) -> `data/ts_latents/`.
6. Start autopush, then queues through `run_safe.ps1` (see the jobs_*.txt files).
