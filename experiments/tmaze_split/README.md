# Split-latent H-JEPA on the ant T-maze (10–11 Dec)

H-JEPA with z = [z_sv | z_sig]: a small z_sv (where) under Slow SVReg, the rest (what) under SIGReg. Patch:
`ask/worldmodel/hjepa_patch/split_latent_2026-12-11/`. Data: `ask/envs/tmaze/collect.py`.

- `setup_hjepa.ps1`, `train_tmaze.ps1`: set up and train on a lab PC under `ram_guard.py` / `capped.py` (the 10 Dec PC
  crashed on host RAM).
- Run A: only level 1 is a map (lesson 7). Run A2 (level 1 frozen, fresh levels 2–3, more data): levels 2–3 hold a
  map, z_sv xy R² 0.91 / 0.91 (`results/train_tmaze/map_checks_A2_*.json`), and the first model-only walk to food
  (`ask/system1/model_walk.py`, `results/train_tmaze/model_walk_A_success.json`).
- Map checks: `ask/metrics/map_checks_tmaze.py`, `pred_split_tmaze.py`, `map3d.py`.
The trained checkpoints were on a lab PC and are lost.
