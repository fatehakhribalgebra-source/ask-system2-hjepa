# Small trained models

Copy what you need into `data/` before running (see [RESTORE.md](../RESTORE.md)). Large models are not in git.

**Where each model's data came from matters.** Since 27 Nov the rule is that place maps come from the agent's own
play, not from a dataset split. Everything marked *val split* below was built from
`visual_antmaze_medium_stitch_val.h5` (episodes 0–1,249), data that neither H-JEPA's training nor H-JEPA's own planner
used. These models stay here for reproducing old results, not for new claims.

| File | What | Built from | Built by |
|---|---|---|---|
| `rgm/rgm_paper_z3_k64_seed{42,43,44}.pkl` | Paper-style RGM map on z3, K=64. Behind the 76.0 % and 82.1 % results | **val split** | `experiments/antmaze/build/build_rgm_paper.py` |
| `rgm/rgm_paper_z3_k64_train_seed{42,43,44}.pkl` | Same as the 76 % map, but counted from the **train split** (1,250 of the 25,000 episodes of `visual_antmaze_medium_explore_stitch_train.h5`, every 20th). For the fair paired comparison vs gd (1 Dec) | train split | `scripts/runs_2026-12-01/build_train_split_maps.sh` |
| `rgm/rgm_paper_z2_k64.pkl` | Same on z2 (seed 42; scored 5/13) | **val split** | same |
| `rgm/rgm_emeans_z3_k64_seed{42,43,44}.pkl` | Same with e-means clusters (23 Nov) | **val split** | same, `--cluster emeans` |
| `rgm/rgm_stream_curious_B50.pkl` | Map from 50 curious explore episodes, sliding window (24 Nov, seed 42) | agent's play | `experiments/antmaze/build/build_rgm_stream.py` |
| `rgm/rgm_stream_curious_B25.pkl` | Same, 25 episodes | agent's play | same |
| `rgm/rgm_stream_curious_B50_noslide.pkl` | Same, one window per episode | agent's play | same |
| `rgm/rgm_stream_random_B50.pkl` | Same, random explorer | agent's play | same |
| `f3/f3_transitions[_emeans]_seed*.npz` | One-step imagined transitions from H-JEPA's level-3 predictor F3 (23 Nov) | **val split** latents | `experiments/antmaze/build/build_f3_transitions.py` |
| `system2/state_vae_ant_l3.pt` | State VAE over z3, used by the 19 Nov active-inference planners | **val split** (macro-action data) | `experiments/antmaze/baselines/train_state_vae.py` |
| `system2/tschantz_l3.pt` | Tschantz et al. ensemble as a level-3 planner (19 Nov) | **val split** | `experiments/antmaze/baselines/train_tschantz_l3.py` |
| `system2/fountas_z3.pt` | Fountas et al. model as a level-3 planner (19 Nov, dropped) | **val split** | `experiments/antmaze/baselines/train_fountas_z3.py` |

Note on the play maps: the explore episodes started from the start states of eval tasks 0–24 (their goals were
ignored). See `docs/notes/2026-11-24.md` and `2026-11-25.md`.

The Crafter H-JEPA checkpoint and the macro-action VAE moved to `archive/proposal_v0_free_lunch/checkpoints/`.
