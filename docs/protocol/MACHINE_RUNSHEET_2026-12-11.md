# Run sheet: 11 Dec — build the game, collect, train 64 px H-JEPA light

Read `PROTOCOL_FINAL_cue_food_tmaze.md` first (sections 0–6). This sheet says what to do today, in what order, and
under which rules.

**What changed since yesterday:**
- **Yesterday's machine crashed** (host RAM) and its work was lost. So today the rules in section 0 come first, and
  training uses the light settings of protocol 4.2b.
- **Scope:**
  - 64 px H-JEPA only;
  - DINO at 224 px later, only if 64 px works and there is compute;
  - System 2 = the 8 Dec Friston agents, unchanged, with normal counts; the only change is that outcomes come
    from vision;
  - kernels / soft counts later.
- **The game is Friston's:** the cue at C, absorbing arms A/B, and the colour game in the same three-arm maze.
- **The PDFs' math** is not to be implemented as written (protocol 5.6).

**Order:**
1. T1 env, T2 expert (G1), T3 videos (G2), T4 collector pilot (G3);
2. start the collection;
3. T5 and T5b (light, CPU): during the collection only if the 60 % RAM budget allows, otherwise after it;
4. after it finishes, T6 training;
5. after training, T7.

## 0. Ground rules (read first; they are not optional)

**This machine is ephemeral: closing it deletes everything.** The previous machine crashed from running out of RAM
and all its work was lost. So:

1. **Save as you go.**
   - Work on branch `work-2026-12-11`.
   - After **every** task: `git add -A && git commit -m "<task>: <result>" && git push -u origin work-2026-12-11`.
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
   - **Training:** the light settings of protocol 4.2b, always.
3. **Time-box.** Each task has a time. If a task takes 1.5× its time, push what you have, write down why, and move on.
4. **Gates.** If a gate fails, stop that line of work, push, and report. Don't work around it.
5. **Report** to `docs/notes/2026-12-11_report.md` (update it after each task, and push it).

## 1. Setup (15 min)

- Clone `ask-system2-hjepa`; `git checkout -b work-2026-12-11`.
- Copy the design files into `docs/protocol/`: `PROTOCOL_FINAL_cue_food_tmaze.md`, `model_overview.png`, this
  sheet. Commit and push.
- Python 3.11 or 3.12:
  - `ogbench mujoco gymnasium h5py hdf5plugin imageio[ffmpeg] psutil`;
  - `jax flax optax` (CPU), for the expert;
  - torch, for T6.
- Rendering: `MUJOCO_GL=egl` (Linux/WSL with GPU); without a GPU, `apt install libegl1 libosmesa6`.
- Set up the WSL2 memory cap (section 0) **before anything else runs**.
- Record in the report: total RAM, free disk, GPU, OS / WSL, the 60 % budget in GB, and where persistent storage is.

## 2. T1: environment (30 min)

Create `envs/tmaze/tmaze_env.py` from protocol 2.1–2.4. Start from the verified code in appendix A1 and change it to:
- **PMAP** (three arms), with places **H** = junction (4,3), **C** = centre-arm end (6,3), **A** = left-arm end (4,1)
  and **B** = right-arm end (4,5). The default start is H.
- **The cue at C:** a red disc or an amber box (exactly one per T-maze trial). **Not at the start.**
- **White food** at A and B, shown with p = 0.98 in the baited arm; the **grey "no food" ring** otherwise.
- **Absorbing A and B** (T-maze game): within 1.0 m of the arm end for 2 L1 steps, the outcome shows (eating 40 env
  steps, or the ring 20 env steps) and the episode ends.
- **The balls** `ball_<arm>_<colour>` at A, C and B (colour game). Touching a ball (within 1.0 m for 2 L1 steps)
  gives food + eating if correct, the ring if wrong; then the episode ends.
- **`set_tasks()` override**, and `reset(seed, game, ...)`, always passing `task_info`:
  - `game='tmaze'` takes `cue` and `context` (the baited arm);
  - `game='colour'` takes the 3 ball colours and `outcome` ∈ {`rule`, `random`}.
- **Eating** (protocol 2.4): zero action while eating, and that zero is what's stored.
- **Info** (protocol 2.4 list), including `place` ∈ {H, C, A, B, none}.
- **Image size** is a constructor argument (64 now; 224 stays possible for later).

**Check:** `docs/notes/img/tmaze_views.png` at 64 px:
- the view from H (the cue NOT visible);
- the red cue and the amber cue at C;
- food at A;
- the grey ring at B;
- three balls (one view per arm).

Look at it. **Push.**

## 3. T2: expert walks to every place, gate G1 (20 min)

- Get the expert into `$HJEPA_HOME/ogbench_experts/ant/` (download line in protocol 3.1). Load it like H-JEPA's
  `LocomazeExplorePolicy._load_actor` (`stable_worldmodel/envs/ogbench/antmaze_policy.py` on GitHub branch
  `antmaze-resnet-2026-12-09`).
- `envs/tmaze/expert.py`: `walk_to(env, place, sigma)` with oracle BFS directions. It returns the place actually
  reached, so it can serve as the **walker** of the 8 Dec agents (`walker.walk(from, to)` → arrived place).
- **G1:** 24 walks, σ = 0.2: H→C, H→A, H→B, C→A, C→B, C→H (4 each). Pass if ≥ 22/24 arrive within 300 env steps
  with torso z > 0.3. Measure the peak RAM of this single process. **Push.**

## 4. T3: videos, gate G2 (10 min)

5 episodes:
- T-maze: red + baited A, the agent going H→C→A;
- T-maze: amber + baited B, going H→C→B;
- T-maze: a wrong arm (ring);
- colour game: one correct touch;
- colour game: one wrong touch.

Save mp4s at 64 px (upscaled ×4) to `docs/notes/video/`. Check the G2 list (protocol 3.3). **Push.**

## 5. T4: collector, low-memory pilot (20 min)

- `envs/tmaze/collect.py` (protocol 3.2–3.3): T-maze and colour episodes 50/50. In the data, the cue and the baited
  arm are independent, and colour outcomes are random (1/3). Expert visits as in 3.2; episodes end at the outcome.
- **Output:** H5 shards with H-JEPA key names `pixels`, `action`, `xy`, `qpos`, `qvel`, `ep_offset`, `ep_len`, plus
  the info keys and the seed.
  - `--size 64` (224 later);
  - `--seed-start N --episodes M`;
  - append each episode on finish, with resume support.
- **Pilot with 1 worker, 20 episodes.** Report:
  - peak RAM;
  - fps;
  - KB per frame;
  - % of 8-step windows with eating (≥ 3 %) and with the ring (≥ 2 %).
- **Compute:** safe worker count = floor(0.6 × RAM / peak), at most 8; time and disk for 3000 + 150 episodes.
- **Then start the full collection** with the safe worker count: **1500 train + 100 validation episodes first**
  (enough for the first training run). Shards go to persistent storage. Nothing else heavy runs meanwhile. **Push**
  the code and the command.

## 6. T5 (light; during the collection only if the RAM budget allows, else after): the 8 Dec T-maze agents with outcomes from the perception module, gate G5 (25 min)

Protocol section 5. **Don't re-implement any decision-making or learning:** use `system2/friston_games/tmaze.py` and
`tmaze2016.py` (from branch `antmaze-resnet-2026-12-09`) unchanged, with their normal counts.

- `system2/perception.py`: the only new piece. It produces the agents' symbols:
  - place (H/C/A/B);
  - the cue outcome (none / red / amber);
  - the reward outcome (none / food / no food).

  Today it reads them from env info (place from `xy`, the rest from the info keys) with the 2-step debounce.
  Tomorrow the same interface reads k_sv and k_sig from the world model.
- `system2/play_vision.py`: `play_trial` with `world_outcome` replaced by `perception.py`, and the walker = the expert
  (T2). Nothing else changes.
- **G5 (oracle):** D (original `play_trial`, symbols from the game master) vs V (`play_vision`), on the same schedules
  (`fig4` 32 trials, `reversal` 64, random), contexts and seeds, for:
  - `tmaze2016`;
  - `tmaze` with the cue known;
  - `tmaze` with the cue learned;
  - `tmaze` with the cue learned and sophisticated learning.

  **Pass = bit-identical** beliefs, G, action probabilities, choices and final `a`, `d`. If the walker makes D and V
  differ, use a scripted perfect walker for this gate, then repeat with the expert.
- **Report:** G5 pass/fail per variant; cue-first and food rates next to the 8 Dec R0 numbers
  (`results/friston_games/R0/tmaze_*`). **Push.**

## 6b. T5b (light, same rule as T5): the 8 Dec colour-game agent with outcomes from the perception module, gate G5 (15 min, after T5)

- `three_ball.py` unchanged:
  - `perception.py` adds `vis` (the colour of the ball at the current where) and `feedback` (eating → correct,
    ring → incorrect);
  - choosing colour X = walking to a ball the agent believes is X and touching it.
- **G5 (oracle):** D vs V, 60 trials, the same colours and seeds. Bit-identical rule posterior after each trial, the
  same commit trial, the same committed rule.
- **Report:** G5 pass/fail; commit trial and accuracy next to R0 `threeball_full`. **Push.**

## 7. T6: light training, 64 px H-JEPA (protocol 4.1, 4.2, 4.2b)

1. **Code** (protocol 4.1, the four H-JEPA changes):
   - the top-3 floor and slow on the z_sv slice, SIGReg on the z_sig slice (appendix A2);
   - the two-head predictor;
   - Cov on l2–l3 with a γ ramp;
   - the split planning criterion.

   Config `tmaze_split_l3.yaml` with the **light settings of 4.2b**: `num_workers: 2`, `pin_memory: false`,
   `keys_to_cache` without `pixels`, evaluation off, checkpoints every 1000 steps to persistent storage. **Push.**
2. **Smoke run:** 300 steps on the collected data. Record peak host RAM and GPU memory, loss going down,
   PR(z_sv), PR(z_sig). **Gate:** peak host RAM < 60 % of the machine. If not, apply 4.2b's shrink list in order and
   repeat. **Push** the numbers.
3. **Full run** (only after the collection has finished; one heavy job at a time):
   - check at step ~2000 that PR(z_sig) > 3 and the top-3 std of z_sv ≥ 1; stop and report if PR ≈ 3;
   - push metrics every 2 hours.

## 8. T7: after training (separate light jobs)

- **G4 probes**, in chunks: xy from z_sv; walk / red / amber / food / ring / ball colours from z_sig; k-means on z_sv
  lines up with H / C / A / B.
- **Codebooks:** k-means prototypes for the places (z_sv) and the whats (z_sig); `perception.py` switched from env
  info to these labels (hard argmin, 2-step debounce).
- **G5 (learned labels):** label accuracy ≥ 98 %; choices agree with the oracle run on ≥ 95 % of decisions.
- **Both games** with the H-JEPA planner as the walker (protocol 5.3, 5.5), compared with the oracle runs (T5, T5b)
  and the 8 Dec R0 numbers.

## 9. End of session (5 min)

Update the report with:
- each task: pass/fail, with numbers;
- the peak RAM figures and the worker count;
- the training state (step, PR values) and the exact resume command;
- the open problems.

**Final push.** Then say whether it is safe to close the machine (it isn't, if the collection or training is still
running and its outputs are not on persistent storage).

**Later, not today:** DINO at 224 px (protocol 4.3), only if 64 px passes G4 and there is compute; the kernel / soft
counts version of System 2 (protocol 5.6).
