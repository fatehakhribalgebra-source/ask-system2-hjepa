# Dev, PointMaze-medium long-range (random cells), 50 tasks/seed, 60 model steps

| System 2 | seed 42 | seed 43 | mean % | mean steps (fail = budget) | K |
|---|---|---|---|---|---|
| mpc | 50 | - | 50.0 | 35.6 |  |
| v1 | 56 | - | 56.0 | 39.0 | 64 |
| pg_v1like | 64 | - | 64.0 | 37.4 | 256 |
| pg_B | 66 | - | 66.0 | 38.5 | 256 |
| pg_BA | 76 | - | 76.0 | 31.1 | 256 |
| pg_BAC | 82 | - | 82.0 | 33.0 | 192 |
| pg_BACD | - | - | | | |
| pg_BACDR | - | - | | | |
| pg_BACDRF | - | - | | | |

Ladder (note: rungs are cumulative as queued; a dropped rung means the next rungs still contain it and must be re-run without it):

- pg_v1like: not complete
- pg_B: not complete
- pg_BA: not complete
- pg_BAC: not complete
- pg_BACD: not complete
- pg_BACDR: not complete
- pg_BACDRF: not complete
