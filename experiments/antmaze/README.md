# Visual AntMaze (19 Nov – 9 Dec)

Needs torch, the H-JEPA repo with our patch (`ask/worldmodel/hjepa_patch/`), its released `ant_hjepa_l3` seed 42 and the
AntMaze data; `scripts/restore_windows.ps1` sets up a lab PC.

- `eval_l3_planner.py`, `run_ant_eval_isolated.py`: the RGM (`ask/system2/rgm_paper.py`) as H-JEPA's level-3 planner, one
  MuJoCo world per process. Gave **76.0 ± 4.2 %** (`results/antmaze/paper_protocol_76pct/`) and, seeded and paired,
  **82.1 % vs 56.4 %** (`results/antmaze/e0_repro_82pct/`). Maps: `checkpoints/rgm/`.
- `run_curious.py`, `life_run.py`: the play map and the first life (51.3 %, 3/20; lessons 8 and 9).
- `build/`: builds the RGM maps from latents. `analysis/`: summaries and paired comparisons.
- `l1/`, `l23/`: our own levels on AntMaze (8 Dec; `results/antmaze/l1/`). `joint/`: the joint three-level ResNet model
  with Slow SVReg (9 Dec): good map checks, 0/50 with gd (`results/antmaze/joint/`, lesson 6).
- `offline_checks/`: quick scripts that exercise the RGM agents on saved maps (not pytest; need the maps and torch).
