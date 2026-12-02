# Machine B log, 2 Dec 2026 (restart after the freeze)

## Setup (done)
- Portable Git 2.56.1 + gh 2.106.0 in `%USERPROFILE%\Tools` (not `%LOCALAPPDATA%`: the Claude app redirects
  writes there). User PATH: `Tools\Git\cmd`, `Tools\gh\bin`.
- **Miniforge** 26.9.4 in `Tools\miniforge3` instead of Miniconda (same reason; conda-forge by default, so no
  Anaconda ToS). Env `hjepa`: Python 3.11.13, torch 2.7.1+cu128, H-JEPA @ 97054ec + our patch, plus
  `gym==0.23.1 accelerate` for temporal-straightening. User env: `HJEPA_HOME=C:\hjepa\data`, `HOME`, `PYTHONUTF8=1`.
- pip install hit `Permission denied` on joblib's test file `joblib_0.10.0_pickle_py27_np17.pkl.xz` (blocked on
  creation, most likely the antivirus). Fix: repack the joblib wheel without `joblib/test/data/`, install it,
  rerun the install.

## Resource safety (built + tested before any heavy job)
| Piece | File | Test |
|---|---|---|
| Autosave every 15 min, files > 50 MB excluded | `scripts/runs_2026-12-02/autopush.ps1` | 60 MB file kept out (`.git/info/exclude`) |
| Watchdog: RAM warn 85 % / kill 92 %, GPU mem kill > 95 % x3, temp/util log | `scripts/runs_2026-12-02/watchdog.ps1` | RAM kill at 43 % (threshold lowered to 40.5 %); GPU kill at 18.3 % (threshold 8 %) after 3 checks; whole tree killed |
| Launcher: WMI-detached, BelowNormal, affinity 0xFFF (2 of 8 cores free), logs/, watchdog | `scripts/runs_2026-12-02/run_safe.ps1` | parent = WmiPrvSE; python BelowNormal, CPUs 0-11 |
| Python limits: workers <= 2, threads cpu-2, GPU fraction 0.85, mmap, 15-min atomic checkpoints + resume | `system2/safe_runtime.py` | `test_safe_runtime.py` (incl. torn checkpoint -> .prev) |

Start any long job with:
`pwsh -File scripts/runs_2026-12-02/run_safe.ps1 -Name <name> python <script> <args>` (stop: `taskkill /T /F /PID <pid in logs/jobs/<name>.json>`).

## Step 1 prep: the lab's 40M model
- Target (temporal-straightening UPDATES.md, full table): **DINOv2 (patch) + proj, 1x384, straightened, Medium:
  24.0 +- 3.3 open-loop GD / 95.3 +- 0.9 MPC-GD.** Checkpoint `medium_cos1e-1_projglobal_dim384_hw1_sgTrue_lr1e-6`
  (528.6 MB on Drive); medium data = states only, 13.3 MB.
- Their PointMaze needs mujoco-py + MuJoCo 210 + d4rl (Linux). Ported to the `mujoco` 3 bindings:
  `system2/ts_compat/maze_model_mj3.py` (same XML/physics; camera as mujoco-py: lookat = median geom_xpos,
  distance = extent, top-down, image bottom-up). To be validated against the world model before any number counts.
- Their `plan.py` starts one subprocess per eval (n_evals = 50): on Windows each is a full Python process.
  Patched to run the envs serially in one process. Patch: `scripts/runs_2026-12-02/patches/`.
- `TS_STATES_ONLY=1`: with goal_source=dset the start/goal frames are rendered by the env, so the dataset only
  needs states/actions; no rendered frames are loaded into RAM.
