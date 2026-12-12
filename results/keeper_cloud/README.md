# Keeper on a cloud machine (12 Dec 2026): can the ant H-JEPA game run on CPU?

Machine: 4 CPU cores, 15 GB RAM, no GPU, MuJoCo with software EGL. Python 3.11, torch 2.7.1 (PyPI), H-JEPA at the
pinned commit with `hjepa_changes/` applied.

## What is missing
- The frozen released `ant_hjepa_l3` seed 42 (`data/ckpts/ant/ant_hjepa_l3/seed42/ant_hjepa_l3_object.ckpt` and
  `normalizer.pt`) is not in this repository (no LFS, no release asset, on no branch), and huggingface.co is not
  reachable from this machine. Nothing else is needed: the walker built and stepped without the val h5 or eval_trajs.
- The fast L3 head `checkpoints/tmaze_colour/fast_l3_D384_lam30.pt` is in the repository.

## CPU timing (untrained stand-in with the released architecture)
`experiments/keeper_cloud/make_random_ckpt.py` builds `ant_hjepa_l3` from its training config (34.8 M parameters) with
random weights and random latent-action queues; `experiments/keeper_cloud/time_cpu.py` times `AntWalker` steps.
The plans are meaningless; GD cost does not depend on the weights, so the seconds carry over.

| | seconds |
|---|---|
| Replan (every 10 env steps: receding horizon 2 x L1 action block 5), open budget | 17.7-19.2 |
| of which L3 GD (90 steps x 400 samples, horizon 5) | 14.9-15.5 |
| L2 GD (90 x 100) | 2.2-2.3 |
| L1 GD (90 x 100) | 1.5 |
| Env step between replans | 0.05 |
| Per env step, H-JEPA planning all levels | about 1.9 |
| Per env step if L3 is skipped (a Dijkstra leg feeding L2/L1 a subgoal) | about 0.4 |

For comparison, the 11 Dec GPU runs (RTX 5070 Ti, `walks.json`): 0.25-0.3 s per env step in the three-ball replays,
0.85 s with the SVReg fast-head L3 cost (`logs/walks_fast.log`).

## What a CPU game would cost
- One walk (median about 190-250 env steps when it arrives): 6-8 min. One three-ball trial (about 3-5 walks, about
  1,000 env steps when walks arrive): about 30-35 min. A failed leg runs to the 700-step cap: 22 min.
- A learning game to commitment and beyond (20 trials): about 10-12 h before any Dijkstra takeover; Dijkstra legs
  would cut the L3 share (about 80 % of planning time).
- Files: `cpu_time_open_budget.json`, `cpu_time_per_level.json`, `cpu_time_budget50.json` (budget 50: the planning
  horizon shrinks with the remaining budget, so replans fall to 3 s at the end).

## Code changes
- `H-JEPA/h_jepa/planning_eval.py` (in `hjepa_changes/hjepa_modified_files.patch`): load the model on CPU when there is
  no GPU.
- `system2/friston_games/ant_walker.py`: the GD solvers run on CPU when there is no GPU.

## Keeper wiring (12 Dec, afternoon)

Code: `system2/friston_games/keeper.py` (KeeperWalker: screens, online place graph, takeover), `three_ball.py`
(`touch=True`: a choice is a touch of the ball where the ant is, U = 8; the G5 default, an assumption until decided),
`play_on_ant.py` (`--screens --takeover --check-screens N --refit-every --rho-min --p-min --ckpt`), and a
`skip_levels` switch in H-JEPA's `hierarchical_solver.solve` (in `hjepa_changes/hjepa_modified_files.patch`).

Checked with the untrained stand-in checkpoint only (crash tests, numbers mean nothing):
- `experiments/keeper_cloud/smoke_keeper.py`: screens read, walks, refit, a forced 3-place route: the graph hop
  planned with levels 2 and 1 only, failed (the ant left the route), and level 3 planned the rest of the leg.
- `play_on_ant.py --screens --takeover` for 2 trials, then `--resume-from` for a third: replay and the saved
  keeper state (ticks, legs, screens) load and play continues.
- Symbolic check (perfect walker, seed 22): the touch game commits to the true rule (32) at trial 12; the symbol game
  at trial 10.

Assumptions to confirm: a failed level-3 leg charges its last crossed edge; a graph hop fails when the posterior mass
on the route stays < 0.5 for two ticks, or dwell in the hop's source place passes tau + 2 sigma + 1 ticks; a tick is
every 5 env steps; places are 64 k-means clusters with no merging.

Dev game, once the checkpoint is here:
`python experiments/friston_games/play_on_ant.py --game threeball --game-seed 22 --trials 40 --after-commit 3 --screens --takeover --check-screens 100 --out results/keeper/threeball_dev`
(resume with `--resume-from results/keeper/threeball_dev/trials.json --out results/keeper/threeball_dev_b`).
