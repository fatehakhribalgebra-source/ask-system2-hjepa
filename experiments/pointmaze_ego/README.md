# First-person PointMaze Large (12 Dec)

World: `ask/envs/pointmaze_ego/world.py` (`EgoMaze`): D4RL Large layout, walls coloured by region, eye-level camera,
food that appears only when eaten. For the Split and Mutual machines (14 Dec).

- `collect.py`: H5 shards laid out like the mouse data, so `experiments/mouse/encode_dino.py` reads them as they are.
- `check_coverage.py`: coverage, object and eating checks, a view sheet (`results/pointmaze_ego/`).
- Tested by `tests/test_pointmaze_ego.py`.
