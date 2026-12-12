<!-- Copied from docs/notes/2026-12-12_pointmaze_ego.md @ pointmaze-ego-2026-12-12 1bc6410 (old repo fatehakhribalgebra-source/ask-system2-hjepa). -->
# First-person PointMaze Large generator (12 Dec 2026)

For Split and Mutual on Monday 14 Dec (plan: "Four machines, 14–15 Dec"). Built and tested on a cloud machine
(4 CPU, no GPU, software OpenGL), not yet on the lab PCs.

## Files
- `envs/pointmaze_ego/world.py`: the world (`EgoMaze`).
- `experiments/pointmaze_ego/collect.py`: the collector, H5 shards laid out like `data/mouse/*`, so
  `experiments/mouse/encode_dino.py` and the mouse trainer's loader read them as they are.
- `experiments/pointmaze_ego/check_coverage.py`: coverage, object and eating checks, the G0 tour, a view sheet.
- `results/pointmaze_ego/test300/`, `results/pointmaze_ego/view224/`: the test numbers and figures below.

## The world
- D4RL Large layout (`LARGE_MAZE` of `system2/ts_compat/maze_model_mj3.py`, copied), same frame (row w, column h ->
  wall at (w + 1, h + 1), 1 m cells), 46 free cells.
- Walls 0.6 m high, coloured by region (6 regions: 2 row bands x 3 column bands), small per-block lightness jitter.
- Unicycle: action (forward, turn) in [-1, 1]^2 -> 1.5 m/s and 3 rad/s targets on velocity actuators; the body is the
  PointMaze particle (sphere, r = 0.1). Env step 0.05 s (5 x 10 ms). About 15 env steps per cell when driving.
- Eye-level camera at 0.3 m along the heading, fovy 90, 224 px. Near plane 1 cm.
- Objects: cue A amber ball, cue B violet block, food yellow cheese wedge; solid but frictionless. Each is present with
  p = 1/2 per episode, independently, in a random free cell, set against one of that cell's walls (so the middle of
  the corridor stays clear). Presence and place use their own seed stream (`ep_obj_seed`), separate from the start pose
  and the behaviour. `reset(present=..., cells=...)` forces them, for the cue–food game's own placement.
- Eating: within 0.3 m of the food for 10 env steps -> 30 env steps of eating scene (agent frozen, food shrinks,
  colours cycle, lamps and confetti). The food then grows back in another random free cell at least 2 cells away.
  No "no food" picture.

## Behaviour
50 % drive episodes (go-to-random-cell segments and OU wandering, OU noise) and 50 % visit episodes (with food present:
a look at the nearest present cue, then the food, then the food again where it grows back; without food: looks at the
present cues; with no object: driving). Stuck (< 5 cm in 20 steps) -> back up and turn for 10 steps.

## Commands
```
# Linux without a GPU (cloud): apt install libegl1 libegl-mesa0 libgbm1, then MUJOCO_GL=egl
# Windows lab PCs: no MUJOCO_GL needed (the mouse world rendered there with the default backend)
python experiments/pointmaze_ego/collect.py --objects --name large_obj_train --seed 0 --workers 4 --episodes 625 --steps 400
python experiments/pointmaze_ego/collect.py --objects --name large_obj_val --seed 777 --workers 4 --episodes 25 --steps 400
python experiments/pointmaze_ego/check_coverage.py --data data/pointmaze_ego/large_obj_train
python experiments/mouse/encode_dino.py --data data/pointmaze_ego/large_obj_train
```
`--seed` gives the same episodes again (per worker, per episode `SeedSequence([seed, worker, episode])`).

## Test on 12 Dec (cloud)
300 episodes x 400 steps, seed 0, 64 px (`test300`); 16 episodes at 224 px for the view sheet (`view224`).
- Places: all 46 cells visited; frames per cell 598 to 7,645 (median 2,064; the middle corridors get the most);
  12.2 distinct cells per episode.
- Headings: every (cell, 8 heading bins) pair has >= 5 frames; heading evenness 0.999.
- Objects present in 48 %, 51 %, 47 % of episodes (cue A, cue B, food); presence correlations between objects
  -0.07 to -0.04. Object x wall-colour region chi-square p = 0.50; object x cell p = 0.22 (sparse). So which object is
  where is not readable from the place.
- Seen when present: cue A 70 %, cue B 66 %, food 74 % of episodes (drive episodes 32–41 %, visit episodes 93–96 %).
  An object is in view in 22 % of all frames.
- Eating: 2.8 % of frames (5.4 % in visit episodes), 119 meals. Below the plan's G0 pilot threshold of 5 %, because
  food is present in only half the episodes. `--p-visit` raises it if needed.
- G0 tour: one drive through all 46 cells in 1,037 steps (52 s), never stuck.
- 224 px frames are about 32 KB each with lzf: 250k frames is about 8 GB per dataset.
- Speed here: 45 fps per worker at 64 px, about 125 fps for 4 workers at 224 px (software rendering, ~16 ms floor per
  frame). The lab GPUs should be faster; the pilot measures it.

## Not tested here
- The Windows lab PCs (rendering backend, multiprocessing spawn): first thing Monday.
- DINOv2 encoding and training (no GPU here).
