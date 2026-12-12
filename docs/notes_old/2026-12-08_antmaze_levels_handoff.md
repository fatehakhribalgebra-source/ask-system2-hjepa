<!-- Copied from docs/notes/2026-12-08_antmaze_levels_handoff.md @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa). -->
# Handoff, evening of 8 Dec 2026

Branch `tmaze-games-2026-12-08`. New PC restored (`scripts/restore_windows.ps1`, AntMaze data downloaded: train split
20.5 GB, val 1.29 GB, ant_hjepa_l3 seed 42; `gd` smoke test 3/3 tasks). Repo at `C:\hjepa`.

## Level 1 on AntMaze: the ~40 M JEPA (long_f05 architecture, frozen DINOv2), 30-min runs

Code: `experiments/antmaze/l1/train_ant_l1.py` (H5 streamed, new 40->10 action and 29->10 proprio encoders, long_f05 warm
start, sliced or `--top m` spectral floor, `--img-size`), `compare_l1.py` (map checks, one model per process),
`encode_l1.py` (latents to fp16 memmap). Ant frames are 64 px with an ant-following camera; position is only in the
floor colour, which frozen DINOv2 (trained with colour jitter) mostly ignores. The H5 action is NaN at the last step of
every episode (handled).

Map checks, 200 held-out val episodes (results/antmaze/l1/compare_*.json):

| level 1 | xy R2 | xy p50 | rho | J | PR |
|---|---|---|---|---|---|
| H-JEPA released (5 epochs, ~380 k steps x 128) | 0.994 | 0.21 | 0.51 | 6.9 | 46.6 |
| ours, sliced floor 0.5/0.25, 224 px (`l1_svreg_30m`) | 0.944 | 1.45 | 0.21 | 4.1 | 3.9 |
| ours, sliced floor 1/0.5, 224 px | 0.938 | 1.67 | 0.09 | 4.3 | 3.9 |
| ours, top-64 floor, 70 px | 0.927 | 1.58 | 0.09 | 6.3 | 2.6 |
| long_f05 warm start | 0.677 | 3.45 | 0.09 | 9.1 | 2.9 |

30 min = ~3 % of the data H-JEPA's level 1 saw. Memory: 3.7 GB RAM, 1.5 GB GPU, ~81 ms/step (224 px sliced).

## Levels 2-3 (stage 2a, level 1 frozen)

`experiments/antmaze/l23/train_ant_l23.py`: H-JEPA recipe (latent MLP, stride 2, learned 4-number macro-action over the
3 lower latents, gated residual predictor) with Slow SVReg (lam 30, beta 1/30). Latents of `l1_svreg_30m` are in
`data/ant_l1/latents/l1_svreg_30m` (not in git; rebuild with encode_l1.py, ~11 min for train). 2-min smoke: z2/z3 rho up
(0.33/0.38) but **the macro-action leaks the next state**: pred / "nothing changes" = 0.004 (z2), 0.001 (z3), because z2/z3
collapse to PR ~2 and the 4-number action (which sees the end latent, as in H-JEPA) can carry it. Fix options: top-m
floor on levels 2-3, keep the end latent out of the action, or SIGReg.

## Decided by the user tonight

- **AntMaze level 1: switch to the ResNet Slow SVReg model** (system2/slow_svreg.py Encoder, 16.3 M, trained end to end
  from pixels) instead of the frozen-DINOv2 ~40 M model.
- **DINOv2 stays for the new mouse environment** (tomorrow: mouse agent, painted walls, 224 px, gems/food).
- T-maze to be tried again on the new model. Navigation test only once there are 3 levels.
- **Plan for 9 Dec, two machines** (user, end of 8 Dec):
  - Machine 1: AntMaze with the **ResNet** level 1 (Slow SVReg, end to end), then levels 2-3. If the ResNet does well
    with SVReg, keep SVReg; otherwise switch to **SIGReg** (as H-JEPA).
  - Machine 2: build the **mouse environment** for the DINOv2 model (painted walls, 224 px, gems/food); maybe unfreeze
    some of DINOv2's blocks for the upper levels.
- Keep the PC from freezing: lazy H5 reads, <= 2 loader workers, smoke-test memory first, one GPU job at a time.
