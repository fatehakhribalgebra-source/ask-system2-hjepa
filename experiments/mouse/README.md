# The mouse world (9 Dec)

World: `ask/envs/mouse/` (224 px, food and gems). Model: frozen DINOv2 + a JEPA predictor with Slow SVReg.

- `collect.py`, `preview.py`, `encode_dino.py`: data and DINOv2 latents.
- `train_mouse_l1.py`: level 1 (the sliced floor collapsed here too: lesson 5).
- `tmaze_food.py`: the T-maze with a food sensor read from frames: **20/20** arm visits right; cue known 8/8 food;
  results in `results/mouse/`.
The trained model was on a lab PC and is lost; its numbers are in `docs/notes_old/2026-12-09_mouse_env.md`.
