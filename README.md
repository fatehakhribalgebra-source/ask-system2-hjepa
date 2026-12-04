# ASK: System 2 over H-JEPA

MSc AI project (APU). A frozen hierarchical JEPA world model (H-JEPA, kevinghst/H-JEPA) is System 1; System 2
decides what to aim for. Our System 2 is a renormalising generative model (RGM, Friston et al. 2025): it plans over a
map of places counted from experience, predicts the next real latent, and lets H-JEPA's lower levels act as its
reflex.

**The whole story so far, with every number: [docs/HISTORY.md](docs/HISTORY.md).**

## Status (3 Dec 2026)

| | |
|---|---|
| Best AntMaze result | RGM 76.0 ± 4.2 % vs H-JEPA's own planner 73.3 ± 3.5 % (50 tasks × 3 seeds); seeded and paired on tasks 0–12, 82.1 % vs 56.4 % and 46 steps faster |
| Caveat | That map was counted from the **validation split**. Rule since 27 Nov: maps come from the agent's own play or the train split, never validation or test. The planned fair rerun (train-split map, paired vs gd) was **cancelled on 2 Dec**: do not run it |
| PointMaze (lab's ~40M world model) | Known maze solved on both dev seeds (map pointing 3 places ahead: 50/50 twice; lab planner alone 50 % on seed 42). Changed and new mazes are open |
| FrankaKitchen | Goal images, dev tasks. New combinations of objects: steering alone 18 %, with System 2 planning over changes 75 % and 58 % (two training seeds, the seven objects given by us). No world model in it yet: that is next |
| Deadlines | Kitchen 4 Dec · generalise 9–10 Dec · paper 12 Dec |
| **4 Dec** | Kitchen stopped. PointMaze with a JEPA trained on 2,000 mazes: 94 % of goals in a new maze without a map (lab model 56 %; one seed, dev). An explorer that makes its map only from play covers 65 % of an unseen maze in one play. Next: two versions of level 2, goals on its own map, AntMaze, ARC-AGI-3, paper |
| Latest handoff | **[docs/notes/2026-12-04_handoff.md](docs/notes/2026-12-04_handoff.md)** |

## Where this is going: an animal

The end point is not a planner for one benchmark. It is an **animal**: an agent that

- **learns from its own experience**. It plays, and its map of places and moves is counted from what really happened.
  Nothing is handed to it from an offline dataset.
- **dreams**. Between bouts it rehearses in its world model and tests what it imagined against reality.
- **is driven by curiosity**. With no goal, it goes where it has the most to learn.
- **has preferences**. A goal is a preferred observation, and it weighs reaching it against risk and time.
- **builds abstractions**. Places, moves and routes are its "letters, words and sentences", each level slower and more
  general than the one below.
- **plans** over those abstractions, and acts through a reflex it does not have to think about.
- **can act anywhere**. Mazes, pushing objects, games, and abstract spaces such as mathematics, where a "place" is a
  state of a proof and a "move" is a step of reasoning. Nothing in the agent may assume a body, a floor or a fixed
  action set.

Every experiment is a step toward that agent, judged by whether it removes an assumption the animal could not make,
not only by a benchmark score. Design: [docs/design/animal_v1.md](docs/design/animal_v1.md).

## Start here (new machine or new session)

1. **Restore** PointMaze and Kitchen with `scripts/restore_windows.ps1 -Kitchen` (steps in the
   [3 Dec handoff](docs/notes/2026-12-03_handoff.md)). AntMaze: [RESTORE.md](RESTORE.md).
2. **Read** [docs/HISTORY.md](docs/HISTORY.md), then the latest handoff.
3. Set `HJEPA_HOME=<repo>\data`, `HOME=%USERPROFILE%`, `PYTHONUTF8=1`, and use
   `%USERPROFILE%\Tools\miniforge3\envs\hjepa\python.exe`.

## Layout

| Path | What |
|---|---|
| `system2/` | The agents and models: `rgm_paper.py` (the 76 % planner), `rgm_risk.py`, `rgm_curious.py`, `rgm_calib.py`, `rgm_live.py`, `rgm_agent.py`, `rgm_full.py`, `rgm_l3.py`; `reflex_ttt.py`; `slow_svreg.py`, `vjepa_encoder.py`, `vjepa_upper.py`; the 19 Nov level-3 baselines (`tschantz_l3.py`, `fountas_z3.py`, `active_inference.py`) |
| `experiments/antmaze/` | `eval_l3_planner.py` (paper eval with a swappable top planner, `--deterministic --repeat R`), `run_curious.py` (explore, then goals), `life_run.py`, `life_v2.py`, `record_l3_planner.py`, `run_ant_eval_isolated.py` |
| `experiments/antmaze/build/` | Latent sequences, macro-action data, RGM maps (`build_rgm_paper.py` from a dataset, `build_rgm_stream.py` from play), F3 transitions |
| `experiments/antmaze/analysis/` | `e0_summary.py` (repeats, flips, paired speed), `compare_runs.py`, `curious_report.py`, `map_connectivity.py`, `z3_geometry.py`, traces |
| `experiments/antmaze/offline_tests/` | Numpy-only checks of the RGM planners (no simulator) |
| `experiments/antmaze/baselines/` | Training the 19 Nov level-3 baselines |
| `experiments/kitchen/` | FrankaKitchen: data, rendering, V-JEPA encoding, Slow SVReg training, map comparison |
| `experiments/run_queue.py` | Restartable job queue (one log per job in `logs/queue/`) |
| `scripts/runs_<date>/` | The exact job lists and run scripts used on each day |
| `results/` | Indexed in [results/README.md](results/README.md): `antmaze/` by question, `kitchen/`, `free_lunch_exploration/` |
| `checkpoints/` | Small trained models, with where their data came from: [checkpoints/README.md](checkpoints/README.md) |
| `docs/HISTORY.md` | Everything we did, in order |
| `docs/notes/` | Session notes and handoffs, one per day |
| `docs/design/` | Designs: v0 proposal, ASK Animal, action bundle, math approach, Kitchen plan, big JEPA |
| `docs/reports/` | Published reports |
| `logs/<date>/` | Run logs by the date they were committed |
| `hjepa_changes/` | Our patch to H-JEPA (base commit, modified files, new configs) |
| `archive/` | Code and results no longer used, kept just in case: [archive/README.md](archive/README.md) |

Not in git: `data/` (datasets, H-JEPA checkpoints, built maps), `H-JEPA/` (the patched clone), `third_party/`.
