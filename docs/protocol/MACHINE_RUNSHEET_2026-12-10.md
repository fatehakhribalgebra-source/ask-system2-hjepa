# Run sheet: cue–food T-maze preparation (10 Dec, 2 hours; training starts tomorrow)

You are preparing everything so that tomorrow only data collection and training need launching. The full design is
in `PROTOCOL_FINAL_cue_food_tmaze.md`; read sections 0, 2, 3, 4.1, 4.2 and 5 there. This sheet says what to do
today, in what order, and under which rules.

**Scope: today, prepare BOTH; train nothing.**
- **H-JEPA at 64 px (protocol stage A)** is trained and tested **tomorrow**, split across several machines that are
  not connected to each other (section 9).
- **DINOv2 at 224 px (stage B)** is trained **next week**. Today it only gets prepared: the env renders 224, the
  collector takes the size as a flag, and the head code passes a forward test.

**Two games, one env:** the T-maze game and the colour game (three balls, hidden rule; protocol 5b) share the
three-arm maze, the world model and the loop. Colour-game episodes must be in tomorrow's data, so the env and
collector cover both games today.

**Priority if time runs short:** T1–T4 (must), T5 and T5b (should), T6–T7 (could). Section 9 is the plan for tomorrow; write
its configs only if T6 is reached.

## 0. Ground rules (read first; they are not optional)

**This machine is ephemeral: closing it deletes everything.** The previous machine crashed from running out of RAM
and all its work was lost. So:

1. **Save as you go.**
   - Work on branch `prep-2026-12-10`.
   - After **every** task: `git add -A && git commit -m "<task>: <result>" && git push -u origin prep-2026-12-10`.
     Say in your report that it was pushed.
   - Never commit data files. Code, small PNGs, logs and reports only.
2. **Low memory by default.** Don't rely on watching memory: you can't react while a command runs, and if the
   machine freezes, you freeze with it.
   - **Budget:** check total RAM first. Keep the peak below **60 % of RAM** for everything running together.
   - **Measure first:** before any parallel or long job, run one small instance and measure its peak RAM
     (`psutil` or `/usr/bin/time -v`). Only then decide the number of workers.
   - **One heavy job at a time.** Never run collection and training together.
   - **Hard cap:** if on Windows, run everything inside **WSL2**, with `C:\Users\<user>\.wslconfig`:
     `[wsl2]` / `memory=<60 % of RAM>GB` / `swap=8GB`. Run `wsl --shutdown` once after creating it. Then an
     overflow kills only WSL, not Windows. On Linux, start long jobs with
     `systemd-run --user --scope -p MemoryMax=<60 %>G ...`.
   - **JAX (the walking expert):** set `JAX_PLATFORMS=cpu` and `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
   - **Data:** write each episode to disk as soon as it ends. Never keep a whole dataset or shard in RAM. Never
     cache `pixels`.
   - **Later, for training:** `num_workers ≤ 2`, `pin_memory: false`, lazy H5 reads, half batch + gradient
     accumulation 2, `final_probing_decoding_eval.enabled: false`.
3. **Time-box.** Each task has a time. If a task takes 1.5× its time, push what you have, write down why, and move on.
4. **Gates.** If a gate fails, stop that line of work, push, and report. Don't work around it.
5. **Report** to `docs/notes/2026-12-10_prep_report.md` (update it after each task, and push it).

## 1. Setup (15 min)

- Clone `ask-system2-hjepa`; `git checkout -b prep-2026-12-10`.
- Copy the design files into `docs/protocol/`: `PROTOCOL_FINAL_cue_food_tmaze.md`, `model_overview.png`, this
  sheet. Commit and push.
- Python 3.11 or 3.12. `dm_control`'s `labmaze` has no 3.13 wheel; OGBench itself is fine either way.
  - Install `ogbench mujoco gymnasium h5py hdf5plugin imageio[ffmpeg] psutil`, plus `jax flax optax` (CPU)
    for the expert.
  - Install torch only if T6 is reached.
- Rendering: `MUJOCO_GL=egl` (Linux/WSL with GPU); without a GPU, `apt install libegl1 libosmesa6`.
- Record in the report: total RAM, free disk, GPU, OS / WSL. Write down the 60 % budget in GB.

## 2. T1: environment (30 min)

Create `envs/tmaze/tmaze_env.py`. Start from the verified code in protocol appendix A1, but use the **three-arm
PMAP** (protocol 2.1), **white food**, and the ball geoms (A1 note). Add:
- **Amber cue:** a box 1.4 × 1.4, colour `1.0 .65 0`, at the red disc's spot. Exactly one cue is shown per episode.
- **`set_tasks()` override** (no default task may start inside a wall).
- **`reset(seed, game, ...)`:** always pass `task_info`.
  - `game='tmaze'`: takes `cue` and `food_arm` ∈ {left, right, none}.
  - `game='colour'`: takes the three ball colours and an `outcome` mode: `'rule'` for tests, `'random'` (correct with
    probability 1/3) for data.
- **Colour-game choice:** within 1.0 m of a ball for 2 L1 steps gives correct → food + eating, or wrong → a grey
  ring for 20 env steps; the episode ends either way.
- **Eating in `step()`** (protocol 2.4):
  - EAT_STEPS = 40;
  - zero action while eating, and that zero is what's returned and stored;
  - food hue cycles, the light flashes;
  - terminate at the end.
- **Info:** `game`, `eating`, `eat_phase`, `cue_id`, `food_arm`, `ball_colours`, `chosen_ball`, `outcome`, `xy`.

- **Image size** is a constructor argument (`width`, `height`): 64 for H-JEPA, 224 for DINO.

**Check:** `docs/notes/img/tmaze_views.png`, frames from the `wide` camera at 64 px and the same at 224 px:
- T-maze game: red cue, amber cue, junction, food, mid-eating;
- colour game: junction with three balls, one ball of each colour close up, the "wrong" ring.

Look at it: everything must be readable at 64 px. **Push.**

## 3. T2: expert walks the T-maze, gate G1 (20 min)

- Get the expert into `$HJEPA_HOME/ogbench_experts/ant/` (download line in protocol 3.1). Load it like H-JEPA's
  `LocomazeExplorePolicy._load_actor` (`stable_worldmodel/envs/ogbench/antmaze_policy.py` on GitHub branch
  `antmaze-resnet-2026-12-09`).
- `envs/tmaze/expert.py`: a `walk_to(env, goal_ij, sigma)` loop with oracle BFS directions (protocol 3.1).
- **G1:** 21 episodes (7 to each of the 3 arms), σ = 0.2. Pass if ≥ 18/20 arrive within 300 env steps with torso z > 0.3.
  Measure the peak RAM of this single process. **Push.**

## 4. T3: eating videos, gate G2 (10 min)

5 episodes: red + food left, amber + food right, red + none, a colour-game correct choice, and a colour-game wrong
choice. Save mp4s at 64 px (upscaled ×4 for viewing) and at
224 px to `docs/notes/video/` (they're small).

Check:
- both cues are visible at the start;
- the food is visible at the arm end;
- eating is obvious at 64 px;
- the ant is still while eating;
- the stored actions are zeros while eating.

**Push.**

## 5. T4: collector, low-memory pilot (20 min)

- `envs/tmaze/collect.py` (protocol 3.2–3.3):
  - games 50/50 (`--game-mix 0.5`);
  - T-maze episodes: cue 50/50; food 70 % (arm independent of cue) / 30 % none;
  - colour-game episodes: random colours, look at 1–3 balls, then choose; `outcome='random'`;
  - 1–2 random waypoints, then an arm end;
  - σ = 0.2 / 0.5 split 80/20;
  - episodes end at eating or after 400 env steps.
- **Output:** H5 shards with H-JEPA key names `pixels`, `action`, `xy`, `qpos`, `qvel`, `ep_offset`, `ep_len`, plus
  the info keys and the seed.
  - `--size 64` writes `tmaze_cue_food_64`; `--size 224` writes `tmaze_cue_food_224` (next week).
  - `--seed-start N --episodes M`, so different machines collect disjoint seed ranges (section 9).
  - Append each episode on finish, with resume support.
- **Pilot with 1 worker, 20 episodes.** Report:
  - peak RAM of the worker;
  - fps;
  - KB per frame (64 px; also measure 224 px on 5 episodes, for next week's disk planning);
  - % of 8-step windows containing eating (G3: ≥ 3 %), and containing "wrong".
- **Compute and write down:**
  - safe worker count = floor(0.6 × RAM / peak per worker), at most 8;
  - time and disk for 3000 + 150 episodes.
- **Do not start the full collection today** unless this machine stays on all night and the disk fits. Write the
  exact launch command for tomorrow into the report instead. **Push.**

## 6. T5: try the latest loop with oracle labels (25 min)

There's no world model yet, but the latest System 2 loop (protocol section 5 and the figure) can run end to end
today. The true env info stands in for the learned labels, and the expert stands in for the planner. This tests
where / what / why / how and the event list before any training.

- **`system2/event_memory.py`** (protocol 5.2):
  - a record list (never a set);
  - `belief(c, p)` with hard and Gaussian kernels;
  - `G(p) = −C·E[p] − η·Var[p]`, `p* = argmin`;
  - a 2-step debounce helper.
- **`system2/loop_oracle.py`:**
  - **where** = maze cell (i, j) from `xy`;
  - **what** = `cue_id` while the cue is in view, `eating` → food, otherwise walk;
  - **why** = event memory → p* (the arm with the best G);
  - **how** = `walk_to(p*)` with the expert. Re-decide every L1 step (5 env steps); the trial ends at eating or
    600 env steps.
  - **Test rule:** red → left, amber → right. 40 trials, random cue order, empty memory at the start.
- **Unit tests** (`tests/test_event_memory.py`):
  - hard kernels reproduce hand-counted n, m;
  - two identical records count 2;
  - a 1-step flicker doesn't count;
  - eating is counted once per trial.
- **Report:**
  - the learning curve (success per trial; first trial per cue after which the arm is always correct);
  - η = 0 vs η > 0.

  Expected: about 50 % early, near 100 % after a few trials per cue.

**Push** (save the curve as a PNG).

## 6b. T5b: the colour game with priors, oracle labels (15 min, "should" level, after T5)

- `system2/rule_memory.py` (protocol 5b). Reuse the rule space and evidence logic from
  `system2/friston_games/three_ball.py` (on GitHub branches `tmaze-games-2026-12-08` and `antmaze-resnet-2026-12-09`):
  - 81 rules, uniform prior;
  - records = (colour per ball, chosen where, feedback what);
  - log evidence per rule;
  - commit at 16 nats;
  - information-gain choice of which ball to look at before committing.
- `system2/loop_colour_oracle.py`:
  - where = arm from `xy`;
  - what = the true ball colour when within 2 m, plus the `outcome`;
  - how = the expert;
  - 60 trials with `outcome='rule'`.
- **Report:**
  - the commit trial, and whether the committed rule is the true one (centre ball: red → left, green → centre,
    blue → right);
  - accuracy before vs after commit;
  - the no-prior baseline.

**Push.**

## 7. If time is left: T6, H-JEPA 64 px code + tomorrow's configs (no training today)

Add the H-JEPA dataset entry for `tmaze_cue_food_64` (copy `base/ant.yaml`, same proprio merge,
`num_workers: 2`). Then start the 4 code changes in protocol 4.1:
1. the floor/slow on the z_sv slice, SIGReg on the z_sig slice;
2. the two-head predictor;
3. Cov on L2–L3 with a γ ramp;
4. the split planning criterion.

Smoke test only if the pilot data exist (100 steps, report peak RAM). **Push.**

Also write one config per machine for tomorrow (section 9), each a few lines on top of `tmaze_split_l3.yaml`.

## 7b. If time is left: T7, DINO preparation (no training)

- `models/dino_split_head.py`: the stage B head from protocol 4.3.
- Download the DINOv2 ViT-S/14 weights once and record where they're cached.
- **Forward test** on 4 random 224 px frames + proprio (no training):
  - output shapes: z_sv (4, 32), z_sig (4, 352);
  - only blocks 11–12, the final norm and the head have `requires_grad`;
  - report peak RAM/VRAM of the forward pass with batch 64 in bf16.

**Push.**

## 8. End of session (5 min)

Update the report:
- each task: pass/fail, with numbers;
- the peak RAM figures and the chosen worker count;
- the exact commands for tomorrow (collection, then stage A training);
- the open problems;
- what next week's DINO step needs (the collector with `--size 224`, the head from T7, disk for 224 px data).

**Final push.** Then say it's safe to close the machine.

## 9. Tomorrow: training on several machines that are not connected to each other

The machines can't share memory or gradients, so **one model can't be split across them**. What does work is
**independent runs in parallel, one per machine**: the main run, plus the ablations and seeds we'd need anyway.
Averaging independently trained JEPAs doesn't work (each learns its own latent basis), so don't try it.

**Data.** Each machine needs the 64 px dataset. Choose one of these:
- **Shared storage (preferred if one is available):** one machine collects all 3000 + 150 episodes, uploads the shards
  (expected a few GB at 64 px; measure in T4) to cloud storage, and the others download them. All runs then use
  identical data.
- **Fallback:** every machine collects the same seed list itself (`--seed-start 0 --episodes 3150`). OGBench's reset
  noise isn't fully seeded, so the copies may differ slightly. Note that in the results.

**Runs** (all 64 px H-JEPA, low-memory settings; one machine each, in this order of importance):

| machine | run | why |
|---|---|---|
| A | main: split latent, z_sv = 32, top-3, SIGReg 0.09, Cov on L2–L3 ramped, seed 0 | the model |
| B | same as A, but γ = 0 (no independence term) | does the where/what independence help? |
| C | same as A, seed 1 | is the result stable? |
| D | plain H-JEPA (no split; SVReg + slow on the whole z, as in `ant_hjepa_l3_svreg`), seed 0 | baseline |

With only 2 machines, run A and D.

**Rules on every machine:**
- **Own result branch:** `results-2026-12-11-<A|B|C|D>`. Push the config, logs, metrics JSON and small plots every
  2 hours and at the end. Checkpoints go to the machine's persistent storage or cloud storage, never to git.
- **Check at step ~2000:**
  - PR(z_sig) > 3;
  - top-3 std of z_sv ≥ 1;
  - xy probe from z_sv.

  If PR ≈ 3, stop that run and report.
- **At the end:**
  - the G4 probes, plus probes for ball colour and "wrong";
  - the System 2 T-maze test (protocol 5.5) and the colour game (5b), with learned labels and the planner;
  - compare both with today's oracle-label runs (T5, T5b).
