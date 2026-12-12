<!-- Copied from docs/notes/2026-12-09_antmaze_handoff.md @ antmaze-resnet-2026-12-09 2356bdb (old repo fatehakhribalgebra-source/ask-system2-hjepa). -->
# 9 Dec 2026, AntMaze (machine 1): handoff

## Done
- Joint 3-level Slow SVReg (our ResNet build, paper maze recipe): `experiments/antmaze/joint/train_ant_joint.py --mode slow_svreg --tag j_svreg_s0`,
  100k steps, 96 min. Map checks (200 val eps) z1/z2/z3: xy R2 0.994/0.948/0.916, rho 0.91/0.88/0.87, J 2.1/2.3/3.6,
  PR 3.2/2.7/2.5, pvc 0.43/0.54/0.54. H-JEPA released z1: R2 0.994, rho 0.51, J 6.9, PR 46.6.
  Results: `results/antmaze/joint/j_svreg_s0.json`. Checkpoint is local only (data/ant_joint/runs/j_svreg_s0/ckpt.pt).
- Planning with H-JEPA's own GD planner (user decision: GD, compare to the paper's 73 %, do NOT run H-JEPA's model):
  `experiments/antmaze/joint/plan_ant_joint.py` (adapter; fills the 4000 macro-action queues after training).
  - 3-level (ant_l3): **0/50**. Flat level 1 only (ant_flat): **0/10**. Paper: flat 18 %, 3-level 73 %.
  - Inputs checked OK: env pixels = H5 pixels, latent diff 0.000; proprio 29 -> 27 as in training
    (`check_env_match.py`). So the failure is level 1 + GD planning, not the inputs.
  - Earlier PointMaze 90-100 % used OUR GD settings (eval_s2.py: horizon 5, 100 Adam steps, lr 0.1, zero init, last-step cost)
    and SVReg too. Suspects here: PR ~3 (too little leg pose for control), H-JEPA planner settings (horizon 23, lr 0.3) on our latent.
- H-JEPA + Slow SVReg (user decision: take H-JEPA, change only the loss): config
  `hjepa_changes/new_files/h_jepa/config/train/ant_hjepa_l3_svreg.yaml` (copied into H-JEPA/h_jepa/config/train).
  SVReg lambda 10 and slowness 1/10, both / 384 (H-JEPA's MSE is the mean over dims, the paper's is the sum; Adam is
  scale-invariant), gated residual gate_init 0.1, SIGReg off, 2 workers. Slowness fixed to eq. (2): / (2 tr Var).
  Patch regenerated in hjepa_changes/hjepa_modified_files.patch.

## Next
1. Smoke test of H-JEPA + Slow SVReg failed: with `+trainer.limit_train_batches=300` the scheduler gets no
   warmup_steps/max_steps (spt smart defaults fail on estimated_stepping_batches). Was retrying with `+trainer.max_steps=300`
   when stopped. Command (from H-JEPA/h_jepa, HJEPA_HOME=C:\hjepa\data\datasets):
   `python main_hjepa.py --config-name ant_hjepa_l3_svreg subdir=ant/svreg_smoke2 trainer.max_epochs=1 +trainer.max_steps=300 +trainer.limit_val_batches=5 planning_eval.enabled=false resume_every_n_steps=0`
   If it still fails, set optimizer.warmup_ratio=0.01 (main_hjepa builds an explicit scheduler then).
2. Measure time/step, tell the user the full 5-epoch time, then run. Planning eval (ant_l3, 50 tasks) runs at train end.
3. Optional: our level 1 with our PointMaze GD settings, to see if planner settings explain the 0 %.
