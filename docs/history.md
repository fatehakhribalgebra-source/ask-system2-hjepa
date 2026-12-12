# History: the path from 18 Nov to 15 Dec 2026

The path, in order. Each step says what we asked, what we found, and where it sent us. Day notes as they were written
are in [notes_old/](notes_old/); failures are explained in [lessons.md](lessons.md).

## Setting

H-JEPA (kevinghst/H-JEPA) is a frozen three-level world model. Level 1 predicts the next frames, levels 2 and 3 predict
further ahead with learned macro-actions, and a gradient planner (gd) drives the agent. That is System 1. We build
System 2, which decides where to go, on top of it without retraining it.

## Week 1 (18–20 Nov): from patterns to a map

- **18 Nov. Pattern-driven exploration.** Do structured patterns (fractals and others), lifted into the world model's
  latent, explore better than shuffled ones? In AntMaze, FourRoom and Crafter: no separation (AntMaze coverage: fractal
  20.5 ± 3.4 %, shuffled 25.6 ± 1.3 %). Paused after two days. *Lesson 1.*
- **19 Nov. Making H-JEPA run here.** On Windows, every MuJoCo world after the first rendered black frames (*lesson 4*).
  With one world per process, H-JEPA solved 9/13 (paper 73.3 %). Two facts about level 3 fixed the design for what
  followed: its macro-actions live on a LayerNorm shell (*lesson 2*), and it only reaches goals that are real encodings
  (*lesson 3*).
- **19 Nov.** An active-inference agent (Tschantz) as level-3 planner: 8/13 vs gd 9/13.
- **20 Nov. The RGM as level 3.** A renormalising generative model (Friston et al. 2025) counts a discrete map of places
  from experience, plans over it, and hands H-JEPA the latent of a real example of the next place. **76.0 ± 4.2 %** on
  50 tasks × 3 seeds, against the paper's 73.3 ± 3.5 % for gd: on par.

## Week 2 (23–27 Nov): can the agent build its own map?

- **23 Nov.** Trying to beat 76 %: the losses were mostly noise and timeouts. One real bug (dead-end places under the
  1/16 rule) fixed; no new headline.
- **24–26 Nov. The map from play** (CuriousRGM, then one continuous life). 8–9/13 after 25 exploration episodes, and the
  play map once hit 13/13. But the RGM decided only 17 % of the steps, the map was fragmented (*lesson 9*), the full
  protocol gave 51.3 ± 4.4 %, and counting imagined transitions as experience made things worse three times
  (*lesson 8*). First life: 3/20.
- **27 Nov. Where the noise comes from.** Unseeded start-pose settling swung single runs by 4–10 of 13 tasks. With seeds,
  paired: **RGM 82.1 ± 2.6 % vs gd 56.4 ± 5.1 %**, and the RGM reaches goals 46 steps sooner. The user's data rule from
  this day: maps must come from exploration, not from data splits. The 76 % and 82.1 % maps were counted from the
  validation split, so they are kept as "System 2 works when the map is good", not as "the agent builds its map".
- **27 Nov – 1 Dec. FrankaKitchen and V-JEPA 2.1.** Frozen V-JEPA 2.1 holds the content but gives a jagged map. Slow
  SVReg (a variance floor plus slowness) became the rule for every new world model. The paper's sliced floor has a
  loophole at large width (*lesson 5*). No trained model passed every map check. Kitchen was stopped on 4 Dec.

## Week 3 (2–4 Dec): PointMaze, a place graph, then "only from play"

- **2 Dec. The place-graph ladder** (PointMaze, Temporal Straightening build, dev seed 42, 50 tasks). MPC-GD alone
  50 %, PaperRGM 56 %, place graph 64 %, +B 66 %, +A (Dijkstra routes) 76 %, **+C (BMR merge) 82 %**. Each rung adds one
  part and keeps the rest.
- **3 Dec.** Our fast level lets plain steering solve 50/50 tasks with no map (the lab latent: 25/50). The map also
  gets 50/50 once it points 3 places ahead instead of 1. All in one known maze: the released model had memorised it.
  Training on 2,000 generated mazes fixed "where am I?" in unseen mazes.
- **4 Dec. The user's decisions.** System 2 learns only from its own play. Back to PointMaze with the many-maze JEPA
  (`checkpoints/ts_many/long_f05.pt`) as level 1. Places come from the picture. Level 2 must be a real world model.
  Next week is the last week of work.

## Week 4 (7–12 Dec): Friston's games on the ant

- **7 Dec.** Maze generator and weak generative models trained from scratch: did not work.
- **8 Dec. Friston's games played by the ant.** An exact discrete active-inference engine (sophisticated expected free
  energy, Bayesian model reduction) plays the T-maze and the three-ball game over four memorised places, and the frozen
  ant H-JEPA walks between them. Agents alone (**R0**, 64 games): three-ball rule found 64/64, mean 17.1 trials (paper
  19.4). T-maze: cue known 95 % food. Cue learned: the plain novelty agent falls into a "novelty trap" (about 50 %);
  with sophisticated learning food rises from 56 % to 84 % over 32 trials. On the ant, cue known: food 6/6.
- **8 Dec. Our own AntMaze levels.** A ~40 M JEPA on frozen DINOv2 as level 1: map checks below H-JEPA's after 30 min of
  training; the sliced floor collapsed (*lesson 5*).
- **9 Dec.** The joint three-level ResNet model with Slow SVReg had good map checks (xy R² 0.99/0.95/0.92) but solved
  **0/50** with H-JEPA's gd planner (*lesson 6*). The **mouse world** (224 px, food and gems): the DINOv2 food sensor
  judged **20/20** arm visits right; cue known 8/8 food.
- **10 Dec. Protocol day.** The final cue–food T-maze protocol and machine run sheet (`docs/protocols/`). The lab PC
  crashed on host RAM and the day's work was lost.
- **11 Dec. Outcomes from vision.** Gate G5: the 8 Dec T-maze agents, with every outcome read from the ant's camera by
  the perception module, give **bit-identical** results to the symbolic game (192/192 on the R0 schedule); the negative
  control with cue labels swapped fails as it should. The colour game fails G5 by design (*lesson 10*). The split-latent
  H-JEPA (where in z_sv, what in z_sig): in run A only level 1 is a map (*lesson 7*); in **run A2** (level 1 frozen,
  fresh levels 2–3, more data) levels 2 and 3 hold a map too (z_sv xy R² 0.91 and 0.91), and the model alone walked the
  ant to food for the first time. The fast level-3 head walked the ant **10/10**. The scope was then cut to 64 px H-JEPA
  training only.
- **12 Dec.** The first-person PointMaze Large world for this week's machines. This clean repository.

## Week 5 (14–15 Dec): four machines, then the paper

Plan: https://claude.ai/artifact/KinHH9tNJsGyR8t6e2q1Kx. Split and Mutual play the cue–food game; Split (DINO) on the
first-person PointMaze Large. Rival trains one world model from a paper. Keeper keeps the machines and this repo. Runs
end Tuesday 15 Dec, 17:30; the paper is written that evening for 18 Dec. Results will be added here and in the README.
