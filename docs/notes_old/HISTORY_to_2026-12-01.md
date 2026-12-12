<!-- Copied from docs/HISTORY.md @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa). -->
# Project history: System 2 over H-JEPA (18 Nov – 1 Dec 2026)

Everything we did, in order, with the numbers and what each step taught us. Details are in the session notes in
[notes/](notes/); every result folder is listed in [results/README.md](../results/README.md).

## In one paragraph

A frozen hierarchical JEPA world model (H-JEPA, kevinghst/H-JEPA) is System 1. We are building System 2: the part that
decides where to go. The first design (pattern-driven goal proposals for exploration) gave no clear effect and was
paused after two days. Then we found that a renormalising generative model (RGM, Friston et al. 2025) works as H-JEPA's
top level. The RGM plans over a discrete map of places counted from experience, predicts the next real latent, and
lets H-JEPA's lower levels act as its reflex. It matched H-JEPA's own planner on Visual AntMaze (76.0 ± 4.2 % vs
73.3 ± 3.5 %) and beat it on paired, seeded runs (82.1 % vs 56.4 % on tasks 0–12, and 46 steps faster). That map was
counted from the validation split, though. Since then the work has been about the agent building its own map by
playing (the "animal"), and since 27 Nov about a second world: FrankaKitchen with a V-JEPA 2.1 encoder trained for good
maps (Slow SVReg). Deadlines: Kitchen version 4 Dec, generalisation 9–10 Dec, paper 12 Dec.

## Timeline

| Date | Question | Answer | Note |
|---|---|---|---|
| 18 Nov | Do structured patterns (fractal etc.) explore better than shuffled ones, once lifted into a world-model latent? | No separation in AntMaze, FourRoom or Crafter | [design](design/v0_proposal_free_lunch.md), [report](reports/2026-11-18_free_lunch_exploration_report.html) |
| 19 Nov | Does the paper's H-JEPA reproduce on Windows? | Yes after a rendering fix: 9/13 vs paper 73 % | [19 Nov](notes/2026-11-19.md) |
| 19 Nov | Can an active-inference agent be H-JEPA's level-3 planner? | Tschantz agent 8/13 vs gd 9/13; Fountas dropped | 19 Nov |
| 20 Nov | Can an RGM be the level-3 planner? | As an action planner 10/13; as "predict the next place, H-JEPA acts" 13/13, 13/13, 11/13 and **76.0 ± 4.2 %** on 50 × 3 | [20 Nov](notes/2026-11-20.md) |
| 23 Nov | Can we beat 76 %? | Losses were mostly noise and timeouts; found the 1/16 dead-end bug; no new headline | [23 Nov](notes/2026-11-23.md) |
| 24 Nov | Can the agent build the map itself, by playing and imagining? | Yes, partly: 8–9/13 after 25 explore episodes; play-map K=64 hit 13/13 once | [24 Nov](notes/2026-11-24.md) |
| 25 Nov | Why does the play map work? | Mostly it didn't: the RGM decided only 17 % of steps; the map was fragmented | [25 Nov](notes/2026-11-25.md) |
| 26 Nov | Play map at full scale; one continuous life | 51.3 ± 4.4 % (other machine); life 3/20; imagination added as experience hurts | [26 Nov](notes/2026-11-26.md) |
| 27 Nov | Where does run-to-run noise come from? | Unseeded start-pose settling. Seeded: **RGM 82.1 ± 2.6 % vs gd 56.4 ± 5.1 %**, RGM faster | [27 Nov](notes/2026-11-27.md) |
| 27 Nov | Does test-time adaptation of the reflex help? | Better prediction (−10 % / −16 % error), same planning | 27 Nov |
| 27–30 Nov | Kitchen: which encoder gives a good map? | Frozen V-JEPA 2.1 has the content but a jagged map; no trained model passes all checks yet | [30 Nov handoff](notes/2026-11-30_handoff.md) |
| 30 Nov–1 Dec | Designs: hierarchy of JEPA + active-inference blocks; a complete large JEPA | Written, not built | [math approach](design/math_approach.html), [big JEPA](design/big_jepa.md) |

## 1. The first design: pattern-driven exploration (18–19 Nov)

**Idea** ([v0 proposal](design/v0_proposal_free_lunch.md)). The Free Lunch paper (Ertle, Levin & Scheutz 2025) found that
structured patterns driving actions explore better than unstructured ones. We lifted that into H-JEPA's top latent: a
pattern stream drives a fixed reservoir, the reservoir proposes latent goals, an EFE-like score picks one, H-JEPA
reaches for it.

**Results** ([results/free_lunch_exploration/](../results/free_lunch_exploration/)):
- AntMaze, maze coverage: fractal 20.5 ± 3.4 %, shuffled fractal 25.6 ± 1.3 % (n = 3).
- FourRoom: patterns beat random actions (13.7 % vs 6.6 %) but fractal vs shuffled was not significant (Tukey p = 0.999).
- Crafter: random actions had the most achievements (2.7); no pattern beat its control.
- Later AntMaze variants (reservoir v3, VAE generator, CEM, active inference): all in a 14–25 % coverage band.
  Fractal ≥ shuffled in three matched pairs (sign test p = 0.125).

**Lesson.** Raw coverage does not separate the conditions. The question came back later in a sharper form: does
exploration build a map that is *useful for reaching goals*? (Section 6.)

## 2. Making H-JEPA work here, and two facts about its level 3 (19 Nov)

- The "AntMaze does not reproduce (1/11)" problem was a Windows bug: after the first MuJoCo `World` closes, later ones
  render black frames. Fix: one `World` per process. Then H-JEPA solved 9/13 (paper 73.3 %).
- **Level-3 macro-actions live on a LayerNorm shell** (norm 2.033 ± 0.006). Off-shell actions make the predictor F3
  predict steps 2–4 times too large. Every proposal must be mapped through `LN(u)`. Every System-2 run before this used
  off-shell actions.
- **H-JEPA only reaches latent goals that are real encodings.** Given the goal as its level-3 latent it solves 7/8;
  imagined or centroid latents are not reliably reachable. This shaped everything after: the RGM hands H-JEPA the
  latent of a *real* example of the next place.

## 3. Replacing H-JEPA's top planner (19–20 Nov)

Only `level_solvers[3]` is swapped; the rest is the paper's pipeline (`experiments/antmaze/eval_l3_planner.py`).

| Level-3 planner | Tasks 0–12 |
|---|---|
| H-JEPA gradient planner (gd, the paper's) | 9/13 |
| Tschantz et al. active inference, 15-step plan | 8/13 (faster when it succeeds) |
| RGM choosing among 12 macro-action prototypes | 10/13 |
| **Paper-style RGM: predict the next place, H-JEPA acts** | **13/13, 13/13, 11/13** |
| same on z2 instead of z3 | 5/13 (z2 places carry pose) |

**The paper-style RGM** (`system2/rgm_paper.py`): z3 → PCA-whitened → one of 64 k-means places; levels 2 and 3 are runs
of 2 and 4 places with counted transitions; plan backward from the goal over edges whose count is above 1/16 of the
best successor; send the next place's real example latent (medoid) down to H-JEPA level 2 as `[now, target, target]`;
hold the plan for one top-level item while reality matches it.

**Headline (20 Nov), 50 tasks × 3 seeds: 76.0 ± 4.2 %** vs the paper's gd 73.3 ± 3.5 % (on par).

## 4. Trying to beat 76 % (23 Nov)

- Most losses were noise: re-running the same planner solved 10 of the 12 tasks it had lost.
- Failures are timeouts while routing, not failures to finish once at the goal.
- **Bug in the 1/16 rule**: where the ant lingers, the self-transition dominates and every exit falls below 1/16, so the
  place has no way out (15 of 64 places). Fix: exits compete only with exits; F3 one-step imagined transitions remove the
  rest (no-route pairs 11.6 % → 1.3 %).
- e-means clusters: lower error and fewer dead ends, same plans.
- Online learning on top of an offline map changes 0.35 % of the counts: a drop in the bucket.
- Built `rgm_full.py` (filtering, gated learning), `rgm_agent.py` (refusal of failed moves, surprise, EFE fallback),
  `rgm_live.py` (no offline map; states grown while playing; dreaming).

## 5. The map from play: CuriousRGM (24 Nov)

Goal: no fixed 1/16 threshold, no fixed number of states, real epistemic value, map built by playing and imagining.

`system2/rgm_curious.py`:
- **Hop model**: each hop succeeds with probability p ~ Beta, prior from real transitions; dream-only edges get a
  learned trust from how often reality confirmed similar dreams.
- **Risk** = −ln V, V = probability of reaching the goal within the steps left (value iteration). Short and probable both
  count; the deadline decides.
- **Novelty** = expected information gain of a try about p (Beta-Bernoulli, closed form).

Results (tasks 0–12, seed 42, one run each):
- Explore then goals: success rises with exploration for both explorers, 4–5/13 → 8–9/13 after 25 episodes. Curious vs
  random not separated.
- ~70 % of requested hops failed at first; hops to imagined targets 0/18, to real targets 14/34.
- `CalibRGM`: F3 judges each hop and reality calibrates the judge. Hops improve a little, solves do not.
- **K=64 PaperRGM fitted on 50 curious explore episodes with a sliding window: 13/13** (offline map 11/13 that day).
  Without the sliding window 6/13; random play 9/13.

## 6. The play map at scale, and one continuous life (25–26 Nov)

- `system2/rgm_risk.py` (`RiskRGM`): the offline map's counts → Beta hop probabilities → −ln V. On the offline map
  8 → 11/13.
- **The 13/13 play map hardly planned**: the RGM decided only 17 % of steps; the rest were H-JEPA handovers. Its map was
  fragmented (largest strongly connected set 18/64 vs 56/64 for the offline map), because curious play stayed local and
  started from the eval tasks' start states.
- Full protocol, curious play map: **51.3 ± 4.4 %**. Measured on a different machine from the 76 %, so not comparable
  (the same map file gave 13/13, 17/24 and 13/24 on three machines).
- **Imagination added to the map as if it were experience hurts**, three times over: sleep-dreaming in the toy,
  F3-imagined counts (11 → 4/13), and the life run.
- **First life** (`experiments/antmaze/life_run.py`, 7,000 play steps then 20 goals): 3/20. Play stays within ~3 units of
  home; routes run through dreamed states; from step ~9,800 the ant is stuck.
- **ASK Animal design v1** ([design/animal_v1.md](design/animal_v1.md)): layers body / moves / places / routes / self;
  two memories, *seen* and *dreamed*, kept apart; plans only on *seen*; sleep rebuilds the map from the real stream.
- z3 as a map ([results/antmaze/geometry/](../results/antmaze/geometry/)): xy probe R² 0.997, jaggedness 2.2 vs 1.5 for the
  real path, local Spearman 0.82. Baseline for a better world model.

## 7. Reproducibility, speed, and the data rule (27 Nov)

- **Noise source**: before each episode the env settles the ant with unseeded random actions, so every run starts from
  a different pose. Fix: `eval_l3_planner.py --deterministic --repeat R`. Same seed and repeat now replay step for step.
- **Paired, seeded, tasks 0–12 × 3 repeats** ([results/antmaze/val_split_map/e0_repro_82pct/](../results/antmaze/val_split_map/e0_repro_82pct/)):

| | RGM (offline map) | H-JEPA gd |
|---|---|---|
| success, mean ± SE over repeats | **82.1 ± 2.6 %** | 56.4 ± 5.1 % |
| tasks whose outcome flips between repeats | 4/13 | 10/13 |
| median steps, both solved (21 pairs) | **218** | 297 |
| faster in pair | **15** | 5 (sign test p = 0.041) |

- With 13 tasks × 3 repeats, gaps under ~8 points are noise.
- **Reflex test-time adaptation** (AdaJEPA-style, `system2/reflex_ttt.py`): prediction error −10 % (level 1) and −16 %
  (level 2), planning unchanged (76.9 ± 4.4 %, inside the noise). Where it should matter is a changed body (E5, not run).
- **Data rule (user, 27 Nov): maps come from exploration, not from data splits.** The map behind 76 % and 82.1 % was
  counted from validation episodes 0–1,249. The eval tasks are separate expert-grid rollouts, so it is not test
  leakage, but System 2 used data neither H-JEPA's training nor gd used. If an offline stopgap is unavoidable, use the
  train split and say so.
- Action design v2, actions as a fibre bundle via path signatures ([design/action_bundle.md](design/action_bundle.md)):
  written, parked.

## 8. A second world: FrankaKitchen, and the big designs (27 Nov – 1 Dec)

**Plan** ([design/plan_kitchen.md](design/plan_kitchen.md)): same System 2 (RGM places + reflex) on manipulation, with
frozen V-JEPA 2.1 as encoder and a map-shaping objective from the Content–Geometry paper (Slow SVReg).

Done: env, D4RL kitchen data, all 161k frames rendered, V-JEPA 2.1 encoding (~130 frames/s), content readouts, a Slow
SVReg trainer with map checks. Encoders so far (160 held-out episodes):

| Model | J (1 = smooth) | ρ (higher = better) | arm | gripper | light |
|---|---|---|---|---|---|
| frozen V-JEPA 2.1, 4×4 grid | 5.27 | **0.58** | 0.98 | 0.80 | 0.99 |
| ResNet Slow SVReg, sliced floor | **1.23** | 0.29 | 0.77 | 0.39 | 0.45 |
| V-JEPA + LoRA, spectral floor, β = 1/30 | 4.31 | 0.35 | 0.91 | 0.75 | 0.91 |

- The paper's sliced variance floor has a loophole at large D: one inflated direction satisfies it, so "smooth" was
  collapse. A spectral floor stops the collapse but leaves the map jagged.
- **No trained model meets content, J and ρ together yet.** Next run: β = 1 (stronger slowness), then a top-16 floor,
  else fall back to frozen V-JEPA and let the RGM's discrete map do the smoothing.

**Designs written, not built:**
- [design/math_approach.html](design/math_approach.html): one generative model and one expected free energy for perception,
  learning, choice and sleep; a pyramid of JEPA + active-inference blocks; an RGM for every H-JEPA level; upper actions
  as RGM paths.
- [design/big_jepa.md](design/big_jepa.md) (1 Dec): a complete large JEPA from V-JEPA 2.1 plus Slow SVReg, AdaJEPA,
  JEPA-TTT, OpTTA and counterfactual moves; trunk adaptation stages frozen → LoRA → full fine-tune.

## What we learned (across all of it)

1. **A discrete map of real places plus a reflex beats planning in the latent directly**, on AntMaze, when the map is
   good. Sending a *real* example latent down is what made it work.
2. **The map's quality is the whole game.** Fragmented, local or dream-filled maps fail. Connectivity alone is not
   enough either: seed 43's play map was well connected and still weaker.
3. **Imagination must stay a hypothesis.** Every time dreams were counted as experience, results got worse.
4. **Measure carefully.** Unseeded start poses swung single runs by 4–10 of 13 tasks; machines and package versions
   changed results too. Compare only on one machine, with seeded repeats, paired.
5. **Speed is a second result.** The RGM reaches goals ~2–3 level-3 steps sooner, which is also why gd fails near the
   350-step limit.

## Rules in force

From the 27 and 30 Nov handoffs:
- Maps come from exploration, not from data splits (offline stopgap: train split only, and say so).
- Every new world model uses Slow SVReg: good maps first (check J, ρ and content readouts before planning).
- Report means over seeded repeats, never per-task wins; gaps under ~8 points are noise; compare on one machine.
- gd success baseline: the paper's 73.3 ± 3.5 %. Speed: paired steps to goal on the same start poses.
- Pick the best technical option and keep going; stop only for scope, spending or publishing decisions.

## Open questions and next steps (as of 1 Dec)

- **A fair AntMaze comparison.** Rebuild the RGM map from the train split, or from the agent's own play, and run it
  paired with gd on all 50 tasks × 3 seeds × 3 seeded repeats. This replaces the val-split results (76 %, 82.1 %).
  Which train file H-JEPA used (`..._medium_stitch_train` or `..._medium_explore_stitch_train`) still needs checking.
- **Dev and test tasks.** Every RGM variant so far was tuned on tasks 0–12; report tasks 13–49 separately.
- **Make play travel** and keep dreamed states out of goal planning (life runs).
- **Kitchen by 4 Dec**: pick the encoder, build the place map from exploration, reflex, goal evaluation.
- **Parked**: Free Lunch patterns for the action space; action bundle; H-JEPA v2 fine-tune; Push-T; changed-body test
  for reflex adaptation.

## Repository tidy-up (1 Dec)

Files were regrouped so that runs are easy to find and report: live AntMaze code in `experiments/antmaze/`
(`build/`, `analysis/`, `offline_tests/`, `baselines/`), results by question under `results/antmaze/`, notes and
designs under `docs/`, logs by date, and the unused 18–19 Nov code in `archive/`. Results built from the validation
split are grouped under `results/antmaze/val_split_map/` so they can be replaced in one step.
