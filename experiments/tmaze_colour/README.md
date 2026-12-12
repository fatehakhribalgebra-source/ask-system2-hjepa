# T-maze with colour screens and a fast level-3 head (11 Dec)

- `build_z3_seqs.py`, `train_fast_l3.py`: a fast level-3 head with SVReg on H-JEPA's frozen lower levels
  (`checkpoints/tmaze_colour/`).
- `walk_fast.py`: 10 walks of the ant: SVReg head **10/10**, median 189 steps; H-JEPA's own 10/10, median 208.
- `play_colour.py`: the colour game on the ant.
Notes: `docs/notes_old/2026-12-11_tmaze_colour.md`. Needs torch, H-JEPA and its checkpoint.
