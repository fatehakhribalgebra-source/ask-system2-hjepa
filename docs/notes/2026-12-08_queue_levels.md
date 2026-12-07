# Queued for 8 Dec 2026: train levels 1, 2, 3 (AntMaze, SVReg at every level)

Asked by the user on 7 Dec: train L1, L2, L3 after the VAE test, if it fits in an hour; it does not (data download and
several hours of training), so it is queued here. Branch: `generator-2026-12-07`. Read with
[2026-12-07_generator.md](2026-12-07_generator.md) and the design talk of 5-7 Dec (handoff html, section "The plan").

## The recipe (user's plan, 7 Dec handoff html)

- **Level 1 = the ~40 M JEPA** (user, 7 Dec evening): the lab / long_f05 architecture, DINOv2 ViT-S/14 frozen + projector
  (1 x 384) + ViT predictor (6 layers), NOT H-JEPA's ViT-tiny level 1. On AntMaze it is trained on ant frames; warm-start
  the projector and predictor from long_f05 where the shapes match (the action encoder is new: the ant has 8 actions, the
  ball 2); **SVReg instead of SIGReg / stop-gradient**.
  Predictor (decided 7 Dec): adapt long_f05's predictor (it already works in the DINOv2 + projector space), with a new
  action encoder (8 numbers) and a new proprio encoder (the ant's body instead of the ball's x, y, vx, vy); H-JEPA's level-1
  predictor works in its own ViT-tiny space, so it stays the baseline, not a part.
  30-minute runs first, then about 3 h for 100 k steps. Watch the floors' spread (collapse) and whether level 1 keeps the agent.
- **Levels 2-3:** the H-JEPA recipe (MLP 384 -> 384 -> 384 on the latent below, own predictor, stride 2, learned macro-action),
  with SVReg, **trained jointly with level 1**, staged: level 1 first, then levels 2-3 with level 1 unfrozen.
  Watch that level 1 does not simplify itself to make level 2's job easy.
- Environment: AntMaze (user, 7 Dec: "the ant maze, train 3 levels as in the html"). The T-maze comes after, in AntMaze.

## What already exists

- Level 1 code: `experiments/pointmaze_ts/train_many.py` trains exactly this ~40 M JEPA (long_f05) with variance floors;
  it needs an AntMaze data loader (frames of the H-JEPA ant datasets) and the 8-number action. 
- `hjepa_changes/new_files/h_jepa/config/train/ant_hjepa_l3_v2.yaml` (26 Nov), for levels 2-3 only: released ant_hjepa_l3 warm start, level 1
  frozen, levels 2-3 with SVReg (weight 1, 256 projections, floor 1) + slow term + gated residual predictor. Our H-JEPA patch
  (`hjepa_changes/hjepa_modified_files.patch`) carries the svreg loss. Starting point: copy to `ant_hjepa_l3_v3.yaml`, give
  level 1 the same svreg block (sigreg off), and add the staging (freeze_levels: [] in stage 2, lower lr for level 1).
- `system2/slow_svreg.py`: our SVReg / Slow SVReg trainer (Kitchen); the variance-floor code to reuse if the patch lacks a piece.

## Steps, in order

1. If `handoff_2026-12-06.patch` (cloud design talk, 9 commits) has turned up, apply it first: `git am handoff_2026-12-06.patch`.
2. Restore AntMaze (RESTORE.md, AntMaze part). **Tell the user the sizes before downloading.** Known: the explore-stitch
   train split is 21,977,637,109 bytes; check which train file the released ant_hjepa_l3 used before downloading it.
3. Check that the released 3-level ant model loads and that `eval_l3_planner.py --planner gd` runs on tasks 0-2
   (the Windows black-frame trap: one World per process, `run_ant_eval_isolated.py`).
4. Stage 1: the ~40 M level 1 on AntMaze frames with SVReg (train_many.py + an ant loader), 30-minute run; read the floors'
   spread and the level-1 prediction error on held-out data.
5. Stage 2: levels 2-3 the H-JEPA way on top of it (input = level 1's latent, stride 2, learned 4-number macro-action,
   own predictor, SVReg), then jointly with level 1 unfrozen; 30-minute runs, then the long run if both look healthy.
6. Evaluate: paper protocol, H-JEPA's own planner (gd) on the new levels vs the released ones, seeded and paired.

Memory: the PC has 31 GB RAM and a 16 GB GPU; run one GPU job at a time. Push often: the PC is wiped on restart.
