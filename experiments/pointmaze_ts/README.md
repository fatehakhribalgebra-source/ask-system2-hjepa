# PointMaze, Temporal Straightening build (2–7 Dec)

World: `ask/envs/pointmaze_ts/` (the Temporal Straightening repo's maze). Needs torch and that repo's checkpoints.

- `eval_s2.py`, `summarize_s2.py`: the place-graph ladder, dev seed 42, 50 tasks, 60 model steps (`results/pointmaze_ts/s2/`):
  MPC-GD alone 50 % → PaperRGM 56 → place graph 64 → +B 66 → +A Dijkstra 76 → +C merge **82 %**.
  Seeded test runs: `results/pointmaze_ts/repro_mpc_gd_s100..s102/`.
- `train_levels.py`, `encode_split.py`: the fast level (`checkpoints/ts_levels/`).
- `many_mazes.py`, `train_many.py`, `slow_many.py`: the many-maze JEPA (`checkpoints/ts_many/long_f05.pt`).
  `slow_many.py` needs `geometry_unseen.py`, which was not copied.
- `train_hops.py`: `hops_picture.pt` (sides open or wall from the picture: 82 % / 84 % in unseen mazes).
- `explore_cells.py`, `explore_jepa.py`, `play_world.py`, `dream_maps.py`, `dream_sides.py`: exploration and dreamed
  hypotheses (`results/pointmaze_ts/explore/`, `dreams/`).
