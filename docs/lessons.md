# Lessons: the failures we keep on purpose

Each failure changed the design. Each entry gives the number that showed it, the cause as far as we know it, and what
we changed. The day notes in [notes_old/](notes_old/) hold the full tables.

1. **Structured patterns did not explore better than shuffled patterns** (18–19 Nov). AntMaze coverage: fractal
   20.5 ± 3.4 %, shuffled fractal 25.6 ± 1.3 % (n = 3). FourRoom: patterns beat random actions (13.7 % vs 6.6 %), but
   fractal vs shuffled was not significant (Tukey p = 0.999). *Cause:* not established; the effect we looked for was
   not there to explain. *Changed:* the line was paused after two days, and System 2 became a planner over a map.

2. **Level-3 actions live on a LayerNorm shell** (19 Nov). H-JEPA's level-3 macro-actions have norm 2.033 ± 0.006.
   Off-shell actions make the predictor F3 predict steps 2–4 times too large. Every System 2 run before this used
   off-shell actions. *Changed:* every proposal goes through `LN(u)`.

3. **Only real encodings are reachable** (19 Nov). Given the goal as a level-3 latent of a real frame, H-JEPA solves 7/8.
   Imagined or centroid latents are not reliably reachable. *Changed:* System 2 hands System 1 the latent of a real
   remembered example of the next place. This is what made the RGM work (76 %).

4. **Windows black frames** (19 Nov). After the first MuJoCo `World` closes, later ones render black frames, so "AntMaze
   does not reproduce (1/11)" was a rendering bug. *Changed:* one `World` per process (see
   `experiments/antmaze/run_ant_eval_isolated.py`). Then 9/13, as in the paper.

5. **The sliced variance floor collapses on DINO features** (30 Nov Kitchen; 8–9 Dec AntMaze and mouse). The paper's
   sliced floor (Slow SVReg eq. 1) is met by one inflated direction, which lifts every random slice. Participation ratio
   fell to about 2–4 (H-JEPA's level 1: 46.6). *Changed:* a spectral (top-m) floor, which stops the collapse but leaves
   the map jagged; then the split latent (a small z_sv under SVReg, the rest under SIGReg).

6. **The joint ResNet model: good maps, 0/50 with gd** (9 Dec). Three-level Slow SVReg on AntMaze had xy R²
   0.99/0.95/0.92 and ρ 0.91/0.88/0.87, yet H-JEPA's gradient planner solved 0/50 (flat level 1: 0/10; paper 73 % and
   18 %). The inputs were checked identical to training. *Cause, suspected:* participation ratio about 3 leaves too
   little leg pose for control, and H-JEPA's planner settings (horizon 23, lr 0.3) do not suit our latent. *Changed:*
   keep H-JEPA and change only its loss.

7. **Run A's upper levels were not a map** (11 Dec). Split-latent H-JEPA, run A: level-1 z_sv is a map (ρ 0.88,
   J 2.47 vs 1.61 real), but level-2 and level-3 z_sv were not (xy R² 0.26/0.34, ρ 0.1–0.2, J 11–15). The upper levels
   kept position in z_sig instead. *Changed:* run A2 froze level 1, trained fresh levels 2–3 on more data without the
   covariance term above level 1: z_sv xy R² 0.91 / 0.91.

8. **Imagination counted as experience hurt** (24–26 Nov), three times over: sleep-dreaming in the toy world, F3-imagined
   transition counts (11 → 4/13), and the life run (routes through dreamed states, stuck from step ~9,800).
   *Changed:* two memories, *seen* and *dreamed*, kept apart; plans use only *seen*; dreams stay hypotheses to test.

9. **The play map fragmented** (25–26 Nov). The 13/13 play map hardly planned: the RGM decided 17 % of steps. Its largest
   strongly connected set was 18/64 places (offline map: 56/64), because curious play stayed local and started from the
   evaluation start states. Full protocol: 51.3 ± 4.4 %. *Changed:* coverage is measured first; connectivity is checked
   (`ask/metrics/map_connectivity.py`).

10. **G5 fails on the colour game** (11 Dec). With outcomes read from vision, 0/8 games were identical to the symbolic
    game (8 games × 60 trials). Both still found the true rule 8/8 (accuracy D 0.958, V 0.967). *Cause, not a bug:* the
    8 Dec agent may choose a colour before it has looked where that colour is. The symbolic game scores the colour
    symbol, while the ant must touch a ball, which may have another colour (33 of 231 touches). *Open:* making the two
    the same game needs a design decision (choice = touch a ball, which changes `three_ball.py`). Not worked around.

## Rules that came out of these

- Maps come from exploration, not from data splits (27 Nov), and System 2 learns only from its own play (4 Dec).
- Every new world model passes map checks first: xy R², ρ, jaggedness J, participation ratio (`ask/metrics/`).
- Report means over seeded repeats, paired, on one machine. Gaps under about 8 points are noise.
- A gate that fails is reported, not worked around.
