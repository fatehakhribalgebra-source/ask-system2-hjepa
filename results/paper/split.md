# Split (SV map half + SIG event half), first-person PointMaze Large, 14 Dec 2026

**Result: negative. All three SVReg weights (10, 30, 100) failed the 10k-step gate, so no run went to 50k steps.**
No KL term and no top-k floor were used. Single seed (0) per weight.

## Gate at 10k steps (z_sv, val; `split_sv*.json`)

| SVReg weight | 10 | 30 | 100 | needed |
|---|---|---|---|---|
| xy R2 | 0.660 | 0.796 | 0.823 | 0.85 |
| path rho | 0.059 | -0.007 | -0.015 | 0.5 |

## Final checks on val, at step 10,000 (`split_sv*_final.json`)

| | sv10 | sv30 | sv100 |
|---|---|---|---|
| xy R2 from z_sv | 0.662 | 0.804 | 0.830 |
| path rho from z_sv | 0.062 | -0.022 | -0.032 |
| participation ratio z_sv (of 192) | 2.3 | 2.4 | 2.6 |
| participation ratio z_sig (of 192) | 2.0 | 3.9 | 4.7 |
| food AUC from z_sig, linear probe | 0.999 | 0.999 | 0.998 |
| food AUC from z_sig, nearest exemplar | 0.997 | 0.998 | 0.998 |
| cue purity, k-means on z_sig | 0.589 | 0.533 | 0.533 |
| cue purity, chance | 0.533 | 0.533 | 0.533 |
| cue from z_sig, linear balanced accuracy | 0.946 | 1.000 | 1.000 |
| Gaussian MI(z_sv, z_sig), nats | 219.6 | 171.7 | 156.9 |
| MI floor, rows shuffled | 0.07 | 0.16 | 0.25 |
| MI floor, episodes swapped | 0.52 | 1.22 | 1.77 |
| leak: xy R2 from z_sig | 0.663 | 0.812 | 0.836 |
| leak: cue from z_sv, linear balanced accuracy | 0.793 | 1.000 | 1.000 |
| leak: food AUC from z_sv, linear probe | 0.997 | 0.994 | 0.994 |

Cue checks use 90 val looks (A 42, B 48); food uses 1,603 eating and 38,397 other frames.

## What went wrong (`diagnose.json`)

| | sv10 | sv30 | sv100 |
|---|---|---|---|
| z_sv PC1 / PC2: variance share (share of the PC explained by heading) | 57% (15%) / 32% (12%) | 48% (98%) / 43% (98%) | 46% (98%) / 42% (98%) |
| path rho, only pairs with the same heading (< 20 deg) | 0.228 | 0.241 | 0.220 |

1. **The latent shrank to a few dimensions.** At weights 30 and 100 the two large ones are the agent's heading, so latent
   distance measures where the agent looks, not how far it is along the maze.
2. **The two halves did not split.** They carry the same information: MI is far above both floors, place is as readable
   from z_sig as from z_sv, and at weights 30 and 100 the cue is perfectly readable from z_sv.
3. **Food and cue information is in z_sig** (linear probes), but k-means finds the cue at about chance, so it is not a
   dominant direction there. It is in z_sv too, so this is no evidence for the split.
4. **The gate is high for these inputs.** A linear readout of the raw input (DINOv2 + proprio) gives xy R2
   0.825 and path rho 0.151, both below the gate.

Likely cause, not tested: heading is given directly in the proprio and follows from the turn action, so it is the cheapest
thing that satisfies the variance floor. Nothing in the loss tells the two halves to hold different things.

## Setup and limits

- Data: 1,000,000 train frames (2,500 episodes, seed 0), 40,000 val frames (100 episodes, seed 777). Eating:
  2.8% / 4.0% of frames. Object place vs wall-colour region: p = 0.19 / 0.90.
- The simulator's eating flag in the proprio was set to 0 for the model; it was used for scoring only.
- SVReg weight changed between runs; slowness 0.1 (last 4 dims of z_sv) and SIGReg 0.09 stayed fixed. SIGReg = the repo's
  `sigreg`, per time step, 1024 directions.
- Same maze in train and val (new episodes), so this says nothing about new mazes.
- Not comparable one to one with the content-geometry paper (arXiv 2611.35007): it trains encoders from scratch on 5k (U-maze)
  and 20k (Medium) first-person frames, without objects, and has no Large maze.
- Data were collected with MuJoCo 4.1.0 (a separate environment); the main environment has 3.14.0.

## Files

- Code: `experiments/pointmaze_ego/train_split.py`, `eval_split.py`, `diagnose_split.py`, `write_split_report.py`
- Numbers, PCA maps and logs: `results/pointmaze_ego/split/`
- Checkpoints, fp16, step 10,000 (`checkpoints/pointmaze_split/`; sv100 is in git, the others are on the lab PC only):

| file | MB | SHA-256 |
|---|---|---|
| split_sv10_fp16.pt | 31.4 | `0e52ec7f719e1644c1daf1758d8de2ca5ca77889ec4e868afe10d5d926c6dd20` |
| split_sv30_fp16.pt | 31.4 | `c8cf2ac839e6b95c5c446e8059385f448ca534ea2b9b9e8a99ed1a6b705f2b3d` |
| split_sv100_fp16.pt | 31.4 | `f1ec5ac5d8d76d786edebd45ff76c0fd81fd5e635d217f4f234ff38fe29e8131` |
