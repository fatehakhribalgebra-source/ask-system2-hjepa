# Protocols

One protocol per study. Each says what is run, on which data and seeds, what is reported, and which gate must pass.

| Study | Protocol | Gate |
|---|---|---|
| AntMaze, RGM as level 3 (20–27 Nov) | 50 tasks × 3 seeds, the H-JEPA paper's eval; seeded start poses and paired runs from 27 Nov. See `experiments/antmaze/README.md` | success vs gd 73.3 ± 3.5 % |
| PointMaze place-graph ladder (2–4 Dec) | dev seeds 42 and 43, 50 tasks, 60 model steps; test seeds 100–102 untouched. See `experiments/pointmaze_ts/README.md` | each rung kept only if it helps on both dev seeds |
| Friston games, agents alone R0 (8 Dec) | 64 games, 32 trials (T-maze) or 64 trials (three-ball), γ = 16, perfect walker; seeds per game index | `scripts/check_g4.py` part 3 |
| Cue–food T-maze, outcomes from vision (10–11 Dec) | [cue_food_tmaze_2026-12-11.md](cue_food_tmaze_2026-12-11.md), run sheet [runsheet_2026-12-11.md](runsheet_2026-12-11.md) | G1 expert walks, G5 bit-identical |
| This week's four machines (14–15 Dec) | plan page https://claude.ai/artifact/KinHH9tNJsGyR8t6e2q1Kx | to be filled in after the runs |
