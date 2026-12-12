<!-- Copied from docs/notes/2026-12-11_tmaze_colour.md @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa). -->
# 11 Dec 2026: T-maze with colour screens, fast L3 head, route System 2 (branch `tmaze-colour-screen-2026-12-11`)

Machine: Windows 11, RTX 5070 Ti 16 GB, 31 GB RAM. Base: the 8 Dec T-maze branch (`tmaze-games-2026-12-08`).
Model walking: frozen released `ant_hjepa_l3` seed 42. Agent: `system2/friston_games/tmaze.py`, unchanged.

## 1. Fast level on L3 only (as the PointMaze fast level, 2 Dec)
`experiments/tmaze_colour/build_z3_seqs.py` (val split, 1250 episodes, z3 every 20 env steps + the 20 actions) and
`train_fast_l3.py` (MLP head 384 -> 2048 -> 384 + gated residual predictor over one L3 step, pred + 30 x SVReg).
6000 steps in 65 s. Head: `checkpoints/tmaze_colour/fast_l3_D384_lam30.pt`.

| L3 latent | xy R2 | rho | J | PR |
|---|---|---|---|---|
| frozen z3 | 0.998 | 0.617 | 7.85 | 22.7 |
| **SVReg head, 6k (used)** | 0.996 | **0.907** | **3.20** | 4.1 |
| SVReg head, 30k | 0.996 | 0.873 | 3.31 | 5.2 |
| Slow SVReg head, top-10 floor, 6k | 0.995 | 0.783 | 4.28 | 8.6 |
| L3 itself retrained with SVReg (L1-2 frozen, 6000 steps, H-JEPA weight 1.0) | 0.997 | 0.592 | 6.88 | 19.3 |

The L3 retrain barely moved the map (likely the SVReg weight is too small against H-JEPA's mean-over-dims MSE).
Training slowed 2.6 -> 0.5 it/s once GPU memory hit 15.6/16 GB; stopped in the final validation, step-6000 weights used.

## 2. Colour screens instead of the game master
`system2/friston_games/colour_screen.py`. On arrival the view becomes one colour: amber / violet (cue at C), green /
grey (food / no food at A, B); elsewhere the normal view. System 2 encodes the frame (encoder -> z3 -> fast head) and
takes the nearest recorded screen latent ("k-means": 20 recorded poses per screen). Check at 20 new poses: static
100/100 (fast head margin >= 3.8x; z3 1.3x), flash 100/100 (4.8x). No confusion, static colours used.
Place of arrival still from xy (as 8 Dec); the latent place matched every time.

## 3. Walking with the SVReg head on L3 (`system2/friston_games/fast_l3_cost.py`)
H-JEPA's L3 planner scores its plan as |g(pred z3) - g(goal z3)|^2 (PointMaze "Rfast"); L3 model, L2, L1 unchanged.
10 walks (`walk_fast.py`): SVReg 10/10, median 189 steps; H-JEPA's own 10/10, median 208.

## 4. Games (cue known, 6 trials, seed 0)
| walker | food | cue first | screens read right |
|---|---|---|---|
| H-JEPA's own L3 | 3/6 (trials 4-6: ant stuck 2.5 m N of H, never re-settled) | 6/6 | 24/24 |
| **SVReg L3 + re-settle after a failed walk** | **6/6** | 6/6 | 14/14 |

## 5. Cue learning (learn_soph, game seed 22, stop 3 trials after commit; commit = P(amber|A), P(violet|B) >= 0.8)
Reference, perfect walker + game master (offline): commits at trial 19, food every trial after 12.
- `learn_soph_fast6k` (SVReg L3 walker): identical to the reference trial by trial so far (running).
- `learn_soph_hjepa_stuck` (normal L3): a failed walk to C in trial 3 lost the amber look; from trial 9 it went straight
  to B every time (P(amber|A) stuck at 0.49). Stopped at trial 14.
- `learn_soph_hjepa_cells` (normal L3 + route System 2): running.

## 6. Route System 2 (`system2/friston_games/route_walker.py`)
Two System 2s: the Friston agent chooses the place; a route System 2 plans the shortest path over maze cells (known
layout, oracle BFS) and gives H-JEPA a checkpoint at every cell on the way (exemplar goal images per cell).
H->A via cell (2,4) 162 steps, A->H 198, H->B via (4,4) 263: 3/3.

## Resume
Python: `%USERPROFILE%\Tools\miniforge3\envs\hjepa\python.exe` (restore: `scripts/restore_windows.ps1` steps 1-4;
checkpoint, eval_trajs and val h5 by direct URL from huggingface.co/jepa-world-models/h-jepa, the API was rate-limited).
Env: `HJEPA_HOME=<repo>\data`, `PYTHONUTF8=1`.
```
python experiments/tmaze_colour/play_colour.py --cond learn_soph --trials 40 --after-commit 3 --game-seed 22 --l3 fast --resettle --out results/tmaze_colour/learn_soph_fast6k
python experiments/tmaze_colour/play_colour.py --cond learn_soph --trials 40 --after-commit 3 --game-seed 22 --l3 hjepa --cells --resettle --out results/tmaze_colour/learn_soph_hjepa_cells
```
L3 SVReg retrain (H-JEPA, Windows): `main_hjepa.py --config-name ant_hjepa_l3_l3svreg +optimizer.warmup_ratio=0.01
num_workers=0 loader.persistent_workers=false loader.prefetch_factor=null loader.pin_memory=false` (h5 handles cannot be
pickled for loader workers on Windows).
