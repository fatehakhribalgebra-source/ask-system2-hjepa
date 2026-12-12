# ASK: a System 2 that plans over a frozen hierarchical JEPA

**The idea.** A world model learned by self-supervision (H-JEPA, three levels) is the agent's System 1: it sees, predicts
and walks. ASK adds System 2, the part that decides *where* to go and *what to find out*. System 2 keeps a small
discrete model of the world (places, cues, rules) counted from real experience. It plans over that model with active
inference (expected free energy: reward plus information gain), and it hands System 1 a *real* remembered latent as the
next goal. System 1 walks there with its own planner. Most of the work so far went into one question: when does the
discrete model become a good map?

This repository is the clean version of the work from 18 Nov to 12 Dec 2026. It holds only the code that produced a
reported number, the numbers themselves, and the failures that shaped the design. Everything was copied from the old
working repo (`ask-system2-hjepa`, many branches). Every copied file starts with one line that names its old path,
branch and commit, and every results or checkpoint folder has a `PROVENANCE.md`.

## Start here

```bash
python -m venv .venv && . .venv/bin/activate      # Python 3.10 or 3.11
pip install -r requirements.txt                    # CPU is enough for the checks below
export MUJOCO_GL=egl                               # headless rendering (Linux); on Windows leave it unset
pytest                                             # about 8 min on 4 CPU cores with software rendering
python scripts/check_g4.py --skip-pytest           # G5 gate + the R0 table, about 10 min
```

Linux without a display also needs the EGL libraries: `sudo apt-get install libegl1 libegl-mesa0 libgbm1 libgl1`.
Training code (world models, System 1 heads) needs `pip install -r requirements-train.txt` and a GPU.

`scripts/check_g4.py` is gate G4. It passes when:
1. `pytest` passes;
2. gate G5 gives bit-identical results: the symbolic T-maze game (D) and the same game played by the MuJoCo ant with
   outcomes read from the screen by the perception module (V) agree exactly in every game, 240 games in about 30 s;
3. the agents-alone table R0 matches the 8 Dec 2026 numbers exactly, game by game.

## Results kept

| Result | Number | Where | Date |
|---|---|---|---|
| RGM as H-JEPA's level-3 planner, Visual AntMaze, 50 tasks × 3 seeds | **76.0 ± 4.2 %** vs H-JEPA's own planner 73.3 ± 3.5 % (paper) | `results/antmaze/paper_protocol_76pct/` | 20 Nov |
| Same, seeded and paired, tasks 0–12 | **RGM 82.1 ± 2.6 % vs gd 56.4 ± 5.1 %**, RGM 46 steps faster | `results/antmaze/e0_repro_82pct/` | 27 Nov |
| PointMaze place-graph ladder (dev seed 42, 50 tasks) | MPC-GD alone 50 % → +RGM 56 → place graph 64 → +B 66 → +A Dijkstra 76 → **+C merge 82 %** | `results/pointmaze_ts/s2/` | 2 Dec |
| Friston's agents alone (R0), T-maze, 64 games × 32 trials | cue-first / food: known 0.94 / 0.95, learn 0.43 / 0.48, learn + sophisticated 0.57 / 0.77 | `results/friston_games/R0_2026-12-08/` | 8 Dec |
| Friston's agents alone (R0), three-ball game, 64 games | rule found in 64/64, mean 17.1 trials (median 15) | same | 8 Dec |
| Mouse world: food sensor from DINOv2 frames | **20/20** arm visits judged right | `docs/notes_old/2026-12-09_mouse_env.md` | 9 Dec |
| Gate G5: T-maze agents playing through the ant's camera | **bit-identical** to the symbolic game (192/192 on the R0 schedule) | `results/friston_games/G5_2026-12-11/` | 11 Dec |
| Fast level-3 head (SVReg) walks the ant | **10/10** walks, median 189 steps (H-JEPA's own 10/10, 208) | `docs/notes_old/2026-12-11_tmaze_colour.md` | 11 Dec |
| Split-latent H-JEPA, run A2: upper levels hold a map | level-2 z_sv xy R² 0.14 → **0.91**, level-3 0.24 → **0.91**; first model-only walk to food | `results/train_tmaze/` | 11 Dec |
| This week's four machines (Split, Mutual, Rival, Keeper) | not run yet | `experiments/` | 14–15 Dec |

What each number means, and which ones do *not* hold up, is in [docs/history.md](docs/history.md) and
[docs/lessons.md](docs/lessons.md).

## Layout

```
ask/
  worldmodel/   Slow SVReg loss, V-JEPA encoders, our patches to H-JEPA (split latent, SVReg)
  system1/      the walkers: ant walker, route walker, fast level-3 cost, reflex test-time training
  system2/      the planners: Friston games (T-maze, three-ball), RGM family, place graph, perception, play_vision
  envs/         ant T-maze (MuJoCo), mouse world, PointMaze (Temporal Straightening build), first-person PointMaze
  metrics/      map checks (xy R², ρ, jaggedness J, PR), 3D maps, connectivity
experiments/    one folder per study, each with a README saying what it ran and what it gave
results/        summaries and small JSON (pictures and videos stay in the old repo; see PROVENANCE.md files)
checkpoints/    the small trained models a result needs (147 MB in all)
tests/          pytest
docs/           history, lessons, protocols, and the old day notes (notes_old/) as they were written
scripts/        check_g4.py, restore_windows.ps1 (sets up a lab PC)
```

## What could not be carried over

- **Trained world models from 9–11 Dec** (split-latent H-JEPA runs A and A2, the joint ResNet model, the mouse DINO
  model) lived only on the lab PCs, which were wiped. Their numbers are kept; their checkpoints are not.
- **The 10 Dec oracle loop** (`loop_oracle`, `loop_colour_oracle`) imported a T-maze constant that the 11 Dec env no
  longer has. It is left out; its numbers are in `docs/notes_old/2026-12-10_prep_report.md` only.
- **Torch code** was copied, compiled and import-checked where torch was not needed, but not run during the clean-up
  (the clean-up machine could not install torch). It runs on the lab PCs as before.
- `experiments/pointmaze_ts/slow_many.py` reads `geometry_unseen.py`, which produced no kept number and was not copied.
- The **colour game** fails G5 by design (see lessons, item 10), so `gate_g5_colour.py` is kept as a record, not a test.
