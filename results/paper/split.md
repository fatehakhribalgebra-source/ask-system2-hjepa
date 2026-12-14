# Split (SV map half + SIG event half), first-person PointMaze Large, 14 Dec 2026

## Evening: the cue and food game (first-person Medium, 8 games x 16 trials)

Friston T-maze: a ball at C means food in arm A, a block means arm B; System 2 (`tmaze.py`, learn_soph) must learn that from
the food. What = raw DINOv2 (nothing trained). Where = Slow SVReg head on DINOv2; the agent steers by it. `game1.mp4`.

| | result |
|---|---|
| food, trials 1-8 | 58% |
| food, trials 9-16 | 78% |
| food, last 4 trials | 30/32 |
| food when it looked at the cue first, trials 9-16 | 49/53 |
| cue reads that kept one group per object (2-means on 12 unlabeled looks) | 76/76 |
| food sense agrees with the simulator | 123/123 |
| walks that reached their goal | 87% of 257 |
| place error while playing, median | 0.18 m |

- Picking an arm blindly gives 50%. The game has no comparison agent here (no cue, scrambled cue), and all games share one set of
  cue groups and one world.
- What is scripted or given: the maze graph and shortest paths, the start place, turning to face the cue, and the last step to the feeding spot
  (simulator positions, done the same way with and without food). System 1 is not a learned planner.
- The place readout uses recorded poses of reference views (the 40k training frames + 30,000 views in random directions).
- The first where head (`theirs_dino_lam1`) was not usable: trained on smooth driving only, it got lost when facing walls. It was
  retrained with 20k extra frames of turning drives (`theirs_dino_mix_lam1`, no objects). An object in view still disturbs the place sense.
- Of the 41 trials without food, 30 picked an arm without looking at the cue first, 5 looked but never reached an arm (stuck at C), and
  6 looked and went to the empty arm. It can get badly lost: the 95th percentile of the place error is 7.1 m.
- The tracker, the food window and the head were fixed on short trial games before this run; this run was done once.

### Same 8 games with a WHITE block or a WHITE PYRAMID (`food_game_white/`, `food_game_pyramid/`)

| | violet block | white block | white pyramid |
|---|---|---|---|
| food, trials 1-8 | 58% | 61% | 61% |
| food, trials 9-16 | 78% | 86% | 86% |
| food, last 4 trials | 30/32 | 32/32 | 32/32 |
| food after looking at the cue first, trials 9-16 | 49/53 | 54/54 | 54/54 |
| walks that reached their goal | 87% | 99% | 100% |
| place error, median / 95th percentile | 0.18 / 7.1 m | 0.07 / 1.2 m | 0.06 / 1.2 m |
| missed: stuck after the cue | 5 | 0 | 0 |
| missed: wrong arm after the cue | 6 | 5 | 5 |
| missed: guessed without looking | 30 | 29 | 29 |

Violet is also a wall colour; with a white block (a colour not on the walls; the palest wall colour is a light blue) the agent
no longer gets lost at the cue. Only cue B changed; same seeds, same model, nothing retrained. The numbers in
the first table are for the violet block. The remaining wrong arms are early trials, before the cue is learned.

## Afternoon 1: the paper's Slow SVReg, recreated (first-person Medium, 20k frames, 20k steps)

| run (Slow SVReg alone, from scratch, weight 10 unless noted) | xy R2 | path rho | local rho | map score | heading R2 | eff. dim |
|---|---|---|---|---|---|---|
| 1. region colours, pre-activation ResNet, loss summed | 0.88 | 0.62 | 0.28 | 0.71 | 0.71 | 2.60 |
| 2. random stripes, plain 5-block ResNet, loss summed | 0.94 | 0.75 | 0.39 | 0.84 | 0.78 | 3.05 |
| 3. as 2, with the lab's earlier code, loss averaged | 0.97 | 0.74 | 0.43 | 0.85 | 0.89 | 7.24 |
| 4. as 3, world + driving matched to the paper's picture and video | 0.99 | 0.87 | 0.50 | 0.79 | 0.98 | 6.62 |
| 5. as 4, whole regulariser x 0.1 | 0.98 | 0.85 | 0.44 | 0.76 | 0.96 | 4.43 |
| 6. as 5, but FROZEN DINOv2 + the lab projector as a where head (same frames) | 0.97 | 0.77 | 0.50 | 0.72 | 0.88 | 4.49 |
| SIGReg-BN alone, world of 2, loss summed, weight 10 | 0.97 | 0.37 | 0.40 | 0.22 | 0.90 | 14.88 |
| **paper, Figure 8** (Slow SVReg / SIGReg-BN) | - | - | - | - | - | **4.6** / 16.7 |

- **Run 5 gives the paper's thin, branching map** (`pca3_medium.png`, `theirs_slow_lam1_pca.png`) with eff. dim 4.4 (paper 4.6).
- What was wrong before: our maze had plain region colours (places looked alike), a camera that was too high, walls that
  were too short, and swerving driving; the encoder was the Cube / PushT one; the loss was summed over the 128 dims.
- Not a proof of an exact copy. The paper publishes no code, no first-person path rho, no learning rate for first-person and no
  loss scale. The x 0.1 weight was chosen after seeing the result of weight 10. Wall patterns are drawn at random in the
  paper's style, driving speed was read off the authors' Large tour video, and planning success (their main score, 92.9%)
  was NOT tested. Runs 2 -> 3 and 3 -> 4 change several things at once. Our drive stays near the corridor middle, which by
  itself makes the map thinner. One seed each.

## Afternoon 2: "where" = a Slow SVReg head on DINOv2, "what" = DINOv2 itself (Large with objects)

No SIGReg, no split, no KL. Where: the lab's projector on DINOv2 patch tokens, D = 128. What: the frozen CLS token.

| | where, weight 1 | what: raw DINOv2 CLS |
|---|---|---|
| xy R2 | 0.916 | 0.674 |
| path rho | 0.617 | - |
| map score | 0.822 | - |
| effective dimension | 6.446 | - |
| ball / block, linear balanced accuracy (chance 0.5) | 0.604 | 1.000 |
| food AUC, linear | 0.998 | 0.9997 |

- **The what needs no training**: k-means without labels separates ball and block perfectly (purity 1.00, 90 val looks).
- **In the matched world too**: 2-means on raw DINOv2 CLS separates ball and block with purity 1.00 (chance 0.56; 19 ball and
  15 block looks, Large, no training, no labels). Few looks, and only two objects that differ in shape and colour.
- **Where head on the matched Medium = run 6 above**: trained on the same 20k frames as run 5, it also gives a thin branching map
  (`theirs_dino_lam1_pca.png`), slightly below the ResNet from scratch, in about 5 minutes. It has not been trained or tested
  with objects in the matched world, so "where ignores the objects" is only shown on the old Large data.
- The where head mostly drops ball / block but still knows about eating. Raw DINOv2 also carries part of the position.
- where_lam1 had slow weight 1, not 0.01 (the slow term was rescaled after it ran).
- The table above uses the OLD Large walls, camera and driving.

## Morning summary (single seed each)

| model | gate | map in z_sv | cue (ball / block) | halves separate? |
|---|---|---|---|---|
| A. DINOv2 summary + proprio, MLP head | failed at 10, 30, 100 | no, a ring of headings | in both halves | no |
| B. lab's head on DINOv2 patch tokens, image only | **passed at 10**, trained to 50k | **yes** | lost from both | no |
| C. paper's encoder from scratch + KL | failed at 10, 30, 100 | partly | mostly in z_sig at 10 and 30 | partly |

## B and C: numbers

B = `train_split_lab.py`: the lab's GlobalProjector (its code, random weights), same loss as A, no KL.
C = `train_split_paper.py`: the Medium recipe of arXiv 2611.35007 (ResNet from scratch, D 128, batch 32, encoder lr 1e-3),
split 64 / 64, plus 0.1 * Gaussian KL( p(sv, sig) || p(sv) p(sig) ). Neither gets proprio. None uses a top-k floor.

| | B lab head, sv10 | C paper + KL, sv10 | C, sv30 | C, sv100 |
|---|---|---|---|---|
| step of the final checks | 50,000 | 10,000 | 10,000 | 10,000 |
| gate at 10k: xy R2 (needed 0.85) | 0.863 | 0.751 | 0.797 | 0.842 |
| gate at 10k: path rho (needed 0.5) | 0.696 | 0.614 | 0.345 | 0.393 |
| xy R2 from z_sv | 0.869 | 0.759 | 0.803 | 0.848 |
| xy R2 from z_sig (leak) | 0.879 | 0.756 | 0.806 | 0.847 |
| path rho from z_sv | 0.689 | 0.616 | 0.350 | 0.401 |
| path rho from z_sig | 0.257 | 0.514 | 0.415 | 0.339 |
| participation ratio z_sv | 3.3 | 2.4 | 4.0 | 5.8 |
| participation ratio z_sig | 5.7 | 2.5 | 2.1 | 2.1 |
| food AUC from z_sig, linear | 0.984 | 0.993 | 0.993 | 0.990 |
| food AUC from z_sv, linear (leak) | 0.982 | 0.976 | 0.915 | 0.931 |
| cue from z_sig, linear balanced accuracy (chance 0.5) | 0.554 | 0.935 | 0.966 | 0.725 |
| cue from z_sv, linear balanced accuracy (leak) | 0.597 | 0.729 | 0.774 | 0.680 |
| cue purity, k-means on z_sig | 0.544 | 0.533 | 0.544 | 0.556 |
| cue purity, chance | 0.533 | 0.533 | 0.533 | 0.533 |
| Gaussian MI(z_sv, z_sig), nats | 123.7 | 83.6 | 81.9 | 81.9 |
| same, with the smoothing used in training | 43.2 | 32.8 | 32.0 | 39.8 |
| MI floor, episodes swapped | 2.53 | 0.41 | 0.47 | 0.57 |

- **B is the first real map**: PC1 and PC2 of z_sv are explained 95% and 92% by the maze cell and 1% each by heading. But the cue is
  close to unreadable from both halves, and z_sig holds position as well as z_sv does.
- A -> B changed two things at once (head + finer image tokens, and no proprio), so the cause of the gain is not isolated.
- **In C the cue leans to z_sig** at weights 10 and 30, not at 100. There is no run of C without the KL, so this cannot be
  credited to the KL.
- **The KL term did not do its job.** At the end of training it read 9.1 / 8.9 / 8.4 nats, while the halves still share the
  amounts in the table. Two faults of this implementation: a 1e-3 smoothing hides near-copies, and (likely) the running
  average over batches blurs the dependence while the latent moves. C is therefore not a fair test of the KL idea.
- C stopped at the 10k gate; the paper trains 20k steps. The paper has no Large maze and no objects, and does not give the
  encoder's widths or stem (the repo's were used).
- MI values of B (2 x 192 dims) and C (2 x 64 dims) are not directly comparable. k-means finds the cue in none of them.

# A. The first run: DINOv2 summary + proprio with the MLP head

**Negative: all three SVReg weights (10, 30, 100) failed the 10k-step gate, so no run of A went to 50k steps.**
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

- Code, in `experiments/pointmaze_ego/`: A `train_split.py`, `eval_split.py`, `diagnose_split.py`; B `encode_patches.py`,
  `train_split_lab.py`; C `train_split_paper.py`; B and C checks `eval_split_lab.py`; this file `write_split_report.py`
- Numbers, PCA maps and logs: `results/pointmaze_ego/split/`
- Checkpoints, fp16 (`checkpoints/pointmaze_split/`; split_sv100, lab_sv10, paperkl_sv10, theirs_slow_lam1, theirs_dino_lam1, theirs_dino_mix_lam1 and where_lam1 are in git,
  the others are on the lab PC only). Steps: lab_sv10 50,000; split_* and paperkl_* 10,000; theirs_* 20,000; where_lam1 25,000:

| file | MB | SHA-256 |
|---|---|---|
| split_sv10_fp16.pt | 31.4 | `0e52ec7f719e1644c1daf1758d8de2ca5ca77889ec4e868afe10d5d926c6dd20` |
| split_sv30_fp16.pt | 31.4 | `c8cf2ac839e6b95c5c446e8059385f448ca534ea2b9b9e8a99ed1a6b705f2b3d` |
| split_sv100_fp16.pt | 31.4 | `f1ec5ac5d8d76d786edebd45ff76c0fd81fd5e635d217f4f234ff38fe29e8131` |
| lab_sv10_fp16.pt | 30.5 | `35aff8b6a9976025f3958bde32bebb89f9afd2d0420f4573d96a67bdb000a989` |
| paperkl_sv10_fp16.pt | 33.1 | `ebf4b6918962c1ee504822d32c5f84e72a41ca6041f188833c784ae9593f6854` |
| paperkl_sv30_fp16.pt | 33.1 | `69315e10015dc007948af0988185f9a451a24561e16a49ce6cd6cb7f6c95df3e` |
| paperkl_sv100_fp16.pt | 33.1 | `446fbc68a1bc56667e9eb15619f4168f008b23192de9a1ee9ed7e590ee422869` |
| theirs_slow_lam1_fp16.pt | 28.6 | `1a42b3f9bf4604a64a3b992f09cb435f48eb9c04af5fde5ac5d9a6e7dcac9cb2` |
| theirs_slow_lam10_fp16.pt | 28.6 | `3acc7a8e4d8993665f20c93b58a0ddf2de8e0bb02f741d7a7e78056ee684d19e` |
| theirs_dino_lam1_fp16.pt | 22.0 | `6bf817016d749cc488dcb49642de7fab657755bf305b7fe26a7a0e50023bbfb7` |
| theirs_dino_mix_lam1_fp16.pt | 22.0 | `9cc067d59c879512d10bf24f76027af204cd0a4f4f71cacdefe819922eca885b` |
| where_lam1_fp16.pt | 22.0 | `743506496ffdbacd9a241aac9453037c077ffa9fcdbffecd04a320ce5920ece9` |
