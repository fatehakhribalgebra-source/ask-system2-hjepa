<!-- Copied from docs/notes/2026-12-07_generator.md @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa). -->
# 7 Dec 2026: the maze generator, first tests (PointMaze, level 1 = long_f05)

Branch `generator-2026-12-07` (from `machine-b-2026-12-04`). Design: everything_in_drawings.html C4-C8 and the user's
prompt_model_aif.html. Papers read today: [2026-12-07_papers.md](2026-12-07_papers.md). One training seed, dev mazes
only (40 held-out random mazes of many_mazes.py, or 40 held-out corridor mazes). Test seeds 100-102 untouched.

## What was built

| Piece | File | What |
|---|---|---|
| Latents | `experiments/pointmaze_ts/generator/maze_generator.py cells` | each free cell of 2,000 training + 43 held-out mazes rendered 3 times (ball in the corridor middle, small offset and speed), encoded by long_f05 (body sense included, as always) |
| Codebook | same | fine k-means K0 = 8192, Bayesian model reduction merge on next-code counts (place_graph.py's method), K by held-out likelihood on 100 training mazes |
| Generator | same, `train` | small GPT from scratch (4 layers, width 256, about 3 M parameters), next code from the walk |
| Generator with moves | `maze_generator_moves.py` | walks are code, move, code, ...; a push into a wall keeps the ball in its cell |
| Checks | `check` in both | 1 predict (vs counting), 2 fade (vs prompt length), 3 where (new vs visited; open or wall for sides never tried) |

Results: `results/pointmaze_ts/generator/codes_*.json`, `check_*.json`, `checkmv_*.json`. Data (not in git): `data/generator/`.

## What happened, in order

1. **Codebook on the place graph's 32-number whitened view: failed.** K went to the largest allowed each time (2048,
   then 6144 of 8192). Codes became nearly one maze each (median 2 mazes per code; 2.9 places of one maze per code).
   Whitening gives the maze-layout directions as much weight as the ball. The generator memorised the training mazes:
   on held-back training mazes its loss rose from the start (7.4 -> 9.0 nats; uniform guess = 8.7). Checks: worse than
   counting inside the walk (6.49 vs 4.40 nats). Not the design's fault: the 32-number view keeps the ball well
   (position R^2 0.93 vs 0.97 for all 384), it is the clustering that follows the maze.
2. **Codebook on the raw latent (C8 as drawn, nearest centroid): works.** K = 4,896 by held-out likelihood; codes
   shared (median 11 mazes per code), 95 % of places with their own code in their maze.
3. **Codes-only walks on it:** checks 1 and 2 pass (3.87 vs 5.17 nats counting; gap to the oracle 4.4 -> 2.5), but the
   generator's own uncertainty was the same for new and visited places (3.35 vs 3.21 nats): it was mostly unsure which
   way the random walker turns. As agreed in the morning, the move was then added to the walk.
4. **Walks with moves: the version to keep.**

| | Random mazes (K 4,896) | Corridor mazes (K 4,528) |
|---|---|---|
| 1 Loss per code: generator / counting in the walk / oracle | 2.26 / 5.93 / 0.39 | 1.97 / 5.02 / 0.43 |
| 2 Gap to the oracle after 1, 16, 63 codes of prompt | 3.39, 1.94, 1.83 | 3.03, 1.53, 1.27 |
| 3 Own uncertainty (minus the oracle's): side never tried, new place / side tried before | 1.76 / 1.01 | 1.74 / 0.83 |
| Open or wall, sides never tried: AUC / right at 0.5 / share of walls | 0.61 / 58 % / 50 % | 0.72 / 65 % / 61 % |
| Open or wall, sides tried before: AUC / right at 0.5 | 0.92 / 84 % | 0.94 / 83 % |

Reference: level 2 `hops_picture` (from the picture, 4 Dec) gets 82 % of sides right in unseen random mazes.

## What it means

- The generator does what C4-C8 ask: it predicts far better than counting, its uncertainty falls as the walk grows,
  and it is less sure about sides it has not tried. It learned something general about mazes, not one maze.
- **It can only imagine what the world's rules allow.** In the random mazes (almost no structure: 0.915 -> 0.886 bits
  per cell with neighbours known, 3 Dec) it guesses untried sides barely better than a coin (AUC 0.61). In corridor
  mazes, which have rules (one-wide corridors, no loops), it does better (AUC 0.72) and keeps less unknown after a long
  walk (1.27 vs 1.83 nats). Use AUC to compare: the share of walls differs between the two families.
- It still knows less about walls than level 2 reading the picture (82 %), as expected in PointMaze: the camera shows
  every wall, and the codes keep mostly where the ball is. The generator's place is where the truth cannot be seen,
  only tried: the T-maze in AntMaze, ARC-AGI-3.
- **Copying is weak:** on sides already tried it is right 83-84 % and keeps about 1 nat of doubt. With perfect copying
  it would be near 100 % and 0. Curiosity built on it would send the agent back to places it already knows. Fixes to
  try: longer walks with more returns, longer training or a slightly bigger model (training stopped at its best dev
  loss after 4,000 of 15,000 steps).

## For the next step (to agree with the user)

- In the agent, the action should be "go to place j" (prompt_model_aif.html), not the 4 pushes, and the sequence must
  say which j was tried: `i, try j, i` (failed) or `i, try j, j` (worked). Codes-only walks failed for exactly this.
- Curiosity in the agent: Info(j) = entropy of "is j next" minus the average entropy after each imagined continuation
  (prompt_model_aif.html); the oracle here was only for measuring.
- Commit rule from Friston et al.: when one hypothesis about the maze wins by 16 nats, stop asking there.
- Exemplars: a code's real exemplar latent comes from some training maze; for H-JEPA to aim at it in a new maze, the
  exemplar should be the latent seen in THIS maze when the code was observed here (or a dreamt one, kept as a guess).
