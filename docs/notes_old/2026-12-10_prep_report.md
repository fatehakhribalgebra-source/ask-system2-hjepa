<!-- Copied from docs/notes/2026-12-10_prep_report.md @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa). -->
# Prep report, 10 Dec 2026 (branch `prep-2026-12-10`)

Run sheet: `docs/protocol/MACHINE_RUNSHEET_2026-12-10.md`. Protocol: `docs/protocol/PROTOCOL_FINAL_cue_food_tmaze.md`.

## Setup

**Machine**

| item | value |
|---|---|
| OS | Windows 11 Education 10.0.26100 |
| RAM | 31.1 GB |
| **60 % budget** | **18 GB** (peak for everything running together) |
| CPU | 16 logical cores |
| GPU | NVIDIA GeForce RTX 5070 Ti (also AMD Radeon integrated) |
| Free disk | C: 166 GB |
| WSL | not installed at start of session |

**Done**
- Repo cloned to `%USERPROFILE%\code\ask-system2-hjepa`, branch `prep-2026-12-10` created from `main` (5404e61).
- `docs/protocol/`: protocol, run sheet, `psi_both.png` committed and pushed (a04abfb).
- `C:\Users\TP130289\.wslconfig` written: `memory=18GB`, `swap=8GB` (takes effect once WSL2 is installed).

**Deviation from the run sheet: no WSL2, Job Object cap instead**
- WSL2 cannot be installed: the account (`techlab\tp130289`) is not a local administrator, and both `wsl --install`
  and `winget install Microsoft.WSL` are refused (0x80073d28, admin required). The `.wslconfig` is written but unused.
- Replacement hard cap: `tools/capped.py` runs any command inside a **Windows Job Object** with a memory limit on the
  whole process tree (default 18 GB). Overflow → `MemoryError` / the job dies; Windows is untouched. No admin needed.
  It also sets `JAX_PLATFORMS=cpu`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, and prints the measured peak
  (`PEAK_MEMORY_GB`, private memory of all child processes, sampled every 0.2 s).
- Tested: 0.5 GB under a 1 GB cap passes; 3 GB under a 1 GB cap → `MemoryError`; a grandchild's 1.2 GB on top of the
  parent's 0.6 GB under a 1.5 GB cap → refused (cap covers the whole tree); peak reads 1.51 GB for a 1.5 GB allocation
  and 1.78 GB for parent 0.6 + grandchild 1.2.
- **Rule from here on: every heavy or long job is started through `tools/capped.py`.**

**Python**
- Python 3.12 (`C:\Program Files\Python312`), venv `.venv` in the repo (git-ignored).
- Installed: `ogbench mujoco gymnasium h5py hdf5plugin imageio[ffmpeg] psutil jax[cpu] flax optax pywin32`.
  Versions: mujoco 4.1.0, jax 0.12.1 (CPU device only).
- torch not installed (only needed at T6).

**Rendering check**
- Native Windows, default MuJoCo GL backend (GLFW/WGL on the RTX 5070 Ti); no `MUJOCO_GL=egl` needed here.
- OGBench ant arena, `back` camera: 64 px and 224 px frames are correct (looked at them).
- Speed, 1 process: about 2000 env steps/s including the pixel render at both 64 and 224 px. That is about 20× the protocol's CPU figure, so collection will be far faster than planned; worker count still to be set from T4's measured peak.
- Peak memory of that one process: 0.90 GB.

## T1: environment — PASS

`envs/tmaze/tmaze_env.py` (`make_tmaze_env(size)`), view sheet script `envs/tmaze/render_views.py`.

- Three-arm PMAP (protocol 2.1), `wide` camera, `set_tasks()` override (start (1,3), goals at the three arm ends),
  every reset goes through `task_info`.
- T-maze game: red disc / amber box cue 1.8 m ahead of the start (exactly one shown); white food disc at the food
  arm's end, or none. Colour game: 9 ball geoms `ball_<arm>_<colour>`, radius 0.6, 1 m beyond each arm-end cell,
  three shown; choice = within 1.0 m for 10 env steps (2 L1 steps); `outcome='rule'` (centre ball: red → left,
  green → centre, blue → right) or `'random'` (correct with p = 1/3).
- Eating (protocol 2.4): EAT_STEPS = 40, zero action applied and returned in `info['action']`, food hue cycles and
  radius pulses 1.0 → 1.3, global light flashes, terminate at the end. "Wrong": grey ring under the ant for 20 env
  steps, then terminate.
- Info keys (all ints/floats, −1 = none): `game, eating, eat_phase, cue_id, food_arm, ball_colours, chosen_ball,
  outcome, wrong, xy, action`, plus `seed` at reset.
- Image size is a constructor argument (64 / 224); observation space follows it.

**Choices not fixed by the protocol**
- Arm index order everywhere: 0 left, 1 centre, 2 right (`food_arm`, `chosen_ball`, ball order).
- The action is also zeroed while the "wrong" ring shows, so "wrong" is a still state like eating.
- Reset is **fully seeded** (protocol 2.5 said OGBench's reset noise is not): the position noise and the warm-up
  actions now use generators seeded from `seed`. Checked: the same seed gives the same start state.
- Colour game, correct choice: food appears at the chosen arm's end and eating starts at once (no walk onto the food).

**Smoke test** (one process, peak 0.77 GB): physics unchanged (nq 15, nv 14, timestep 0.02, frame skip 5); eating
terminates after 40 steps with all applied actions zero; no-food trial never terminates; rule outcomes right for a
correct (centre) and a wrong (left) choice, with the expected step counts (10 + 40, 10 + 20); random outcome 14/60
correct (expected 20 ± 3.7); 1830 env steps/s at 64 px.

**View sheet** `docs/notes/img/tmaze_views.png` (top 64 px ×4, bottom 224 px), looked at:
- red and amber cues readable at the start at 64 px; they are partly under the ant there (it starts about 1 m from the
  cue) and fully visible from the stem. Amber renders yellow-ish, still unlike anything else in the scene.
- junction: all three arms in view; no food and no balls visible from there (food and ball colours are only seen at
  the arm end, as the protocol intends).
- food: white disc clear at the arm end. Measured along the route (food pixels, with food minus without, 64 px):
  0 at the start, stem and junction and up to 6 m from the food; first seen 5 m away (44 px), about 106 px from
  4 m to 2 m, 55 px when standing on it (the ant covers part). Same pattern at 224 px. So the arm choice at the
  junction cannot come from seeing the food. Mid-eating: unmistakable (whole scene flashes orange, food turns colour).
  Note the flash also changes the floor colours that carry the xy signal; protocol 5.1 already takes eating's where
  from the first debounced step.
- colour game: each ball colour clear at its arm end at 64 px; the wrong ring is clearly visible.

## T2: expert walks the maze, gate G1 — PASS (20/21)

- Expert: OGBench `experts.tar.gz` (69 MB) from rail.eecs.berkeley.edu; only `ant/` kept (`params_400000.pkl`,
  4.4 MB, `flags.json`) in `$HJEPA_HOME/ogbench_experts/ant`, with `HJEPA_HOME=C:\Users\TP130289\hjepa_home`
  (set as a user environment variable). Not in git.
- `envs/tmaze/sac_expert.py`: vendored unchanged from upstream H-JEPA (MIT) `stable_worldmodel/envs/ogbench/sac_expert.py`
  at the pinned base commit 97054ec (the loader isn't in this repo). `envs/tmaze/expert.py`: the same shims and
  restore as `LocomazeExplorePolicy._load_actor`; `Expert.act` = actor(qpos[2:] ‖ qvel ‖ BFS direction,
  temperature 0) + N(0, σ), clipped; `walk_to(env, expert, goal_ij, ...)` with an `on_step` hook for the collector.
  One addition: inside the goal cell the direction points at the goal itself (OGBench's oracle subgoal is then the
  current cell centre).
- Arrival = torso within 1.0 m of the arm-end cell centre (the eating distance). Flip = torso z < 0.3 at any step.
- **G1** (`envs/tmaze/gate_g1.py`, σ = 0.2, 64 px, seeds 0–20, 7 per arm): **20/21 pass** (needed 19).
  Mean 147 env steps to arrive (range 128–230). The one failure, seed 16 (right arm), dipped to torso z 0.25
  about 2 m before the arm end at step 231. Seed 18 (right) also needed 230 steps. Paths: `docs/notes/img/g1_paths.png`,
  per-episode numbers: `docs/notes/g1_results.json`.
- **Peak RAM of this single process (env + JAX expert, 64 px): 0.93 GB.** About 1150 env steps/s with the expert in the loop.

## T3: eating videos, gate G2 — PASS

`envs/tmaze/gate_g2.py`: five expert-driven episodes (σ = 0.2), each run at 64 px and at 224 px with the same seed.
Videos in `docs/notes/video/` (`*_64x4.mp4` = 64 px upscaled ×4, `*_224.mp4`; 240–590 KB each), numbers in
`docs/notes/g2_results.json`, key frames (start, half-way, before the event, 5 steps in, last) in
`docs/notes/img/g2_keyframes.png`. Peak RAM 1.17 GB (two envs + expert).

| episode | steps | event | actions zero after it started | drift: first 5 steps / rest |
|---|---|---|---|---|
| 1 red + food left | 183 | eats 40 steps, ends | yes | 0.34 / 0.12 m |
| 2 amber + food right | 179 | eats 40 steps, ends | yes | 0.41 / 0.22 m |
| 3 red + no food | 188 | goes to the left arm end and back to the junction; never ends on its own | – | – |
| 4 colour, correct (centre red → left) | 210 | chooses left, food appears, eats, ends | yes | 0.17 / 0.10 m |
| 5 colour, wrong (chooses right) | 155 | ring 20 steps, ends | yes | 0.34 / 0.07 m |

- **Cues visible at the start**: yes (83 red / 51 amber cue pixels in the first 64 px frame; seen in the key frames).
- **Food visible at the arm end**: yes, white disc in the frame before eating (key frames; numbers in T1).
- **Eating obvious at 64 px**: yes; mean absolute pixel change 85–89 (of 255) five steps into eating.
- **Ant still while eating**: yes after it stops. Zero action = zero motor torque, so the walking momentum carries the
  ant 0.17–0.41 m in the first 5 steps (0.5 s), then it creeps at most 0.22 m over the remaining 3.5 s (about one
  pixel at 64 px). It looks still in the videos.
- **Stored actions zero while eating**: yes, for every step after the one that started eating. The `eating` flag is
  already set on that first step, whose action is the expert's last step onto the food (it is what caused eating).
  The collector stores the action applied at each step, so this is consistent; H-JEPA windows see "walk onto food →
  then zeros".
- **Same trajectory at 64 and 224 px**: yes in all 5 episodes, so the 64 and 224 px datasets can share seeds row for row.

**Env fix found here**: after eating, the light stayed on its last flash colour, so the terminal frame was tinted.
The end of eating now restores the light and the food's size and colour (`tmaze_env.py`).

## T4: collector, low-memory pilot — G3 PASS

Code: `envs/tmaze/collect.py` (collector, `--workers K` splits the seed range over K single-threaded processes),
`envs/tmaze/merge.py` (streams part files into one H5), `envs/tmaze/check_dataset.py` (G3 + format checks).

**Format** = H-JEPA's `World.record_dataset` (read in upstream `stable_worldmodel/world.py` and `data/dataset.py`):
one H5 per dataset with flat per-step arrays plus `ep_offset` / `ep_len`; row t = (o_t, a_t), last action of each
episode NaN (H-JEPA's loader turns NaN into 0); `pixels` uint8 Blosc-lz4, chunks of 100 frames; `step_idx`, `ep_idx`
per step. Keys: `pixels action xy qpos qvel` (proprio = qpos[2:] ‖ qvel = 27, as `base/ant.yaml` merges it), the
probe-only info keys (`eating eat_phase wrong cue_id food_arm ball_colours chosen_ball outcome`) and per-episode
values repeated per step (`ep_seed ep_sigma ep_game ep_flipped`), so no key breaks H-JEPA's per-row slicing.
Every episode is fully determined by its seed (env reset, episode plan and expert noise).

**Deviation from the run sheet: colour-game episodes get up to 600 env steps (T-maze stays 400).** In the first
pilot, 7 of 12 colour episodes hit 400 steps before any outcome: the first look takes about 140 steps, each further
look about 100, so 3 looks + the choice need about 450. The protocol says a colour episode ends at the outcome, and
600 is its test-trial cap. With 600: 11 of 12 had an outcome (the 12th flipped).

**Pilot, 1 worker, 20 episodes, 64 px** (seeds 0–19): peak RAM **0.95 GB**; **1120 frames/s**; **5.37 KB per
frame**; mean episode 357 rows. 8 T-maze (6 with food, 4 ate), 12 colour (4 correct, 7 wrong, 1 none), 1 flip, 5 at
σ = 0.5. **G3: 5.1 % of L1 windows (8 model steps at frame skip 5) contain eating** (≥ 3 % needed); 2.3 % contain
"wrong". Format checks all pass (index, last action NaN and no other NaN, actions zero while eating / wrong,
`ep_idx`, `step_idx`).

**Resume**: dropping the last 2 episodes from the index and cutting `pixels` mid-episode (a simulated crash), then
re-running the same command, gives a byte-identical dataset (sha256 of all arrays equal).

**224 px, 1 worker, 5 episodes**: peak 1.01 GB, 832 frames/s, **37.7 KB per frame**.

**8 workers, 80 episodes, 64 px** (seeds 1000–1079, cap 18 GB): **total peak 4.13 GB** (about 0.5 GB per worker,
single-threaded JAX); about 670 frames/s per worker, **≈ 5400 frames/s together**; 80 episodes in 11 s wall.
Merged file passes all checks: 80 episodes, 28 235 rows, 5.31 KB/frame, eating windows 4.4 %, wrong 2.5 %, 2 flips.

**Worker count**: floor(0.6 × 31.1 GB / 0.95 GB) = 19 → **8** (run sheet maximum). Measured 8-worker peak 4.1 GB,
far inside the 18 GB cap.

**Full run estimate** (3000 train + 150 val, about 355 rows per episode ≈ **1.12 M frames**; the protocol guessed
0.6 M because most episodes run to their step cap):

| | 64 px | 224 px (next week) |
|---|---|---|
| time with 8 workers | ≈ 4 min | ≈ 6 min (832 vs 1120 frames/s per worker) |
| disk, final H5 | ≈ 5.7 GB | ≈ 40 GB |
| disk during merge (parts + merged) | ≈ 11.5 GB | ≈ 80 GB (delete the parts after a successful check) |

Free disk now: 166 GB on C:.

**Not started today** (run sheet: only if the machine stays on overnight; this one is deleted when closed and there
is no shared storage, so the data would be lost). Collection takes minutes, so it is the first thing tomorrow.

**Commands for tomorrow** (PowerShell, repo root, after Setup; train and val are separate files by seed range,
so the split is by episode):

```powershell
$env:HJEPA_HOME = "$env:USERPROFILE\hjepa_home"; $py = ".\.venv\Scripts\python.exe"; $D = $env:HJEPA_HOME   # H-JEPA reads $HJEPA_HOME\<name>.h5
& $py tools\capped.py --cap-gb 18 -- $py envs\tmaze\collect.py --size 64 --name tmaze_cue_food_64 --seed-start 0 --episodes 3000 --workers 8 --out-dir $D
& $py tools\capped.py --cap-gb 18 -- $py envs\tmaze\collect.py --size 64 --name tmaze_cue_food_64_val --seed-start 3000 --episodes 150 --workers 8 --out-dir $D
& $py envs\tmaze\merge.py --out-dir $D --name tmaze_cue_food_64
& $py envs\tmaze\merge.py --out-dir $D --name tmaze_cue_food_64_val
& $py envs\tmaze\check_dataset.py $D\tmaze_cue_food_64.h5 --json $D\tmaze_cue_food_64.check.json
& $py envs\tmaze\check_dataset.py $D\tmaze_cue_food_64_val.h5 --json $D\tmaze_cue_food_64_val.check.json
```

If a command is interrupted, run the same command again: each worker resumes its own part file.

## T5: the latest loop with oracle labels — PASS (learns as expected)

Code: `system2/event_memory.py` (record list, hard / Gaussian kernels, Beta belief, G and p*, 2-step `Debounce`,
`TrialBuilder`), `system2/loop_oracle.py` (the loop), `system2/plot_t5.py`, `tests/test_event_memory.py`.
`system2/__init__.py` now exports lazily, so importing `system2.event_memory` does not need torch (the old exports
still work the same way).

**Unit tests: 8 passed** — hard kernels reproduce hand-counted n, m; two identical records count 2; a one-step flicker
(of where and of what) does not count; eating is counted once per trial, at the where of its first debounced step;
plus: debounce returns the first step's index, ties are broken the same way on every re-decision, soft kernels give
partial credit 0.5 m away, η prefers the less-tried arm.

**Loop**: where = cell centre from xy; what = the cue while the torso is within 3 m of it, food while eating, else
walk (what labels are colour vectors so soft kernels have a metric); why = argmin G over the two arm ends; how = the
expert, re-decided every L1 step (5 env steps); trial ends at eating or 600 env steps; memory starts empty and gets one
record per trial. Exact ties (empty memory) are broken by a random order fixed for the trial. Soft kernels:
σ_sv = 1 m (cells are 4 m apart), σ_sig = 0.2 (colour units). 40 trials (20 per cue, random order), 3 seeds per
condition; 7 conditions in 56 s with 8 processes, peak 3.9 GB.

| condition | success (all / first 10 / last 10) | wrong first arm per run (red, amber) | always right from cue-trial (red; amber), per seed | failures: wrong arm / flipped (3 runs) |
|---|---|---|---|---|
| det, hard, η = 0 | 0.94 / 0.87 / 0.97 | 0.7, 0.3 | 1, 2, 2; 2, 1, 1 | 2 / 5 |
| det, hard, η = 1 | 0.94 / 0.87 / 0.97 | 0.7, 0.3 | 1, 2, 2; 2, 1, 1 | 2 / 5 |
| det, soft, η = 1 | 0.94 / 0.87 / 0.97 | 0.7, 0.3 | 1, 2, 2; 2, 1, 1 | 2 / 5 |
| det, hard, η = 8 | 0.92 / 0.77 / 0.97 | 1.0, 1.0 | 3, 2, 2; 2, 3, 3 | 5 / 5 |
| det, random arm | 0.45 / 0.50 / 0.53 | 10.3, 10.7 | never | 50 / 16 |
| 80/20, hard, η = 0 | 0.82 / 0.80 / 0.83 | 1.0, 0.3 | 1, 2, 7; 2, 1, 1 | 17 / 5 |
| 80/20, hard, η = 1 | 0.82 / 0.80 / 0.83 | 1.0, 0.3 | 1, 2, 7; 2, 1, 1 | 17 / 5 |

("always right from": the cue's trial, counting only trials that entered an arm, from which the first arm entered is
always the rule arm; 1 = right from the start.) Curve: `docs/notes/img/t5_learning_curve.png`; all trials:
`docs/notes/t5_results.json`.

**Reading**
- As expected: the first trial per cue is a coin flip (empty memory), then each cue is right from its 1st–2nd trial;
  late success ≈ 97 %; random arm ≈ 45 %. With 80/20 food, success ≈ 82 %, at the 80 % ceiling of always taking the
  rule arm (the memory updates only between trials, so a trial that finds the rule arm empty ends empty).
- **η = 1 changes nothing here**: Beta variances are at most 1/12, so η·Var never outweighs a difference in E. After one
  success the chosen arm is Beta(2,1) (E = .67) against an untried Beta(1,1) (E = .5); η must reach about 6 before the
  untried arm wins. With **η = 8** the agent deliberately tries the other arm once per cue (exactly 1 wrong first arm
  per cue in every run) and pays for it early (first-10 success .77 vs .87); late success is the same.
- **Soft = hard** here, as it should be: cells are 4 m apart (σ_sv = 1 m) and red/amber are far apart in colour.
  Soft kernels will matter only with learned, noisy labels.
- The remaining failures are flips of the expert (5 per 120 trials at σ = 0.2, about 4 %), not choices.

## T5b: the colour game with priors, oracle labels — PASS (commits to the true rule in 3/3 runs)

Code: `system2/rule_memory.py` (81 rules, evidence, Occam commit, information-gain policy; `PairCounter` baseline),
`system2/loop_colour_oracle.py`, `system2/plot_t5b.py`, `tests/test_rule_memory.py` (7 tests; all 15 tests pass).
`envs/tmaze/expert.walk_to` got an `arrive_dist` argument (default unchanged).

**Reused from `system2/friston_games/three_ball.py`** (branches of 8–9 Dec): the 81-rule space (3 context balls × 3³
colour → ball maps), the likelihood (count 1 on the predicted feedback, 1/32 on none / the other, normalised), the
uniform prior, the Occam commit (best rule's log odds against all others > 16 nats), and the preferences
(0, +2, −6). **Embodied difference**: in v1 the choice was a colour symbol; here it is a ball (walk to it), correct iff
it is the ball the rule names for the context ball's colour (as the env implements the true rule).

**Policy.** Before commit (flat preferences): look at an unseen ball when that raises the best achievable information
gain of the choice (one-step look-ahead over its colour), else choose the ball with the largest expected information
gain about the rule; exact ties go to the nearest ball (walking distance), so the ant does not cross the maze for
nothing. After commit: look at the rule's context ball if unseen, then choose the ball the rule names. Unseen colours
are marginalised in the evidence. Labels: what = the true colour while the torso is within 2 m of the ball, plus the
outcome; where = the arm; how = the expert. A trial ends at the outcome or 600 env steps.

**Results** (60 trials, new random colours each trial, `outcome='rule'`, empty event list; 3 seeds; 37 s with 6
processes, peak 3.1 GB):

| agent | seed | accuracy (all / last 20) | commit trial (0-based) | committed rule | acc before / after commit | looks per trial before / after | centre looked before / after |
|---|---|---|---|---|---|---|---|
| 81-rule prior | 0 | 0.78 / 0.95 | 27 | **true** | 0.57 / 0.97 | 2.29 / 1.00 | 0.96 / 1.00 |
| 81-rule prior | 1 | 0.73 / 0.95 | 34 | **true** | 0.57 / 0.96 | 2.00 / 1.00 | 1.00 / 1.00 |
| 81-rule prior | 2 | 0.77 / 1.00 | 30 | **true** | 0.55 / 1.00 | 2.00 / 1.00 | 1.00 / 1.00 |
| no prior (counts over ball × own colour) | 0–2 | 0.40, 0.55, 0.60 / 0.60, 0.65, 0.65 | never | – | – | 2.9 always | 0.92–1.00 |

- Every miss after commit is a flip of the expert (no outcome), not a wrong choice. Flips/no-outcome: 1–6 per 60
  trials (colour trials walk further than T-maze trials). One unintended choice (lingering near a ball while looking)
  in 360 trials, now handled as a real choice.
- Before commit, accuracy first rises (about 0.8 around trials 10–20) and then falls to about 0.45 just before the
  commit: with flat preferences the agent picks the most informative ball, which near the end is often one it expects
  to be wrong. Evidence grows in steps of about ln 32 ≈ 3.5 nats per informative trial (`t5b_colour_game.png`, right).
- After commit it looks only at the centre (context) ball and goes straight to the rule's ball (1 look per trial).
- The no-prior baseline cannot express "the centre ball decides", so it stays at 0.4–0.65 (it learns the one pair the
  rule makes constant: centre ball green → centre).
- Symbolic check (no ant, 5 seeds): commit at trials 18–28, always the true rule, accuracy 1.00 after commit.
- Not run today: the 8 Dec discrete agent with symbols (v1) as the upper bound; it needs the full v1 game master.

Plot: `docs/notes/img/t5b_colour_game.png`; all trials: `docs/notes/t5b_results.json`.

## T6: H-JEPA split-latent code + tomorrow's configs (no training)

**H-JEPA setup.** `hjepa_changes/` now holds the 9 Dec version (from `antmaze-resnet-2026-12-09`: SVReg, slowness,
gated residual predictor, `ant_hjepa_l3_svreg`) plus today's changes; `tools/save_hjepa_changes.ps1` regenerates the
patch and `new_files/` from a working `H-JEPA/` checkout (the patch was checked to apply cleanly to upstream 97054ec).
H-JEPA needs **Python 3.11** (`requires-python <3.12`) and pins **MuJoCo 3.14.0**: a separate env `.venv-hjepa`
(Python 3.11 from winget, per user, no admin) with `pip install -e ".[train,env]"` and torch cu128.

**The four code changes** (all switched on by config only; existing configs, including run D's, are unchanged):
1. **Slicing** (`hjepa_utils.hjepa_forward`, `loss.SVReg`): with `level<n>.split.sv_dim = 32`, SVReg and slowness act on
   z_sv = z[..., :32] and SIGReg on z_sig = z[..., 32:]. SVReg has the `top` option of protocol A2 (floor on the top-3
   eigenvalues of Cov(z_sv), fp32); with a split, slowness covers the whole z_sv slice.
2. **Two-head predictor** (`models/jepa.ProjectedPredictor`, built in `create_world_model`): a 'where' head
   z_sv' = z_sv + c ⊙ f_sv(z, a) (c per dim, c₀ = 0.1) and a plain 'what' head z_sig' = f_sig(z, a); two separate
   projector MLPs on the shared AR predictor.
3. **Independence term** (`loss.cross_cov_penalty`): γ(step)·‖Cov(z_sv, z_sig)‖_F² on levels 2–3,
   γ(step) = γ·min(1, step / ramp_steps) (`loss.embed.indep`); logged as `indep_loss_level<n>` and `indep_gamma_level<n>`.
4. **Planner criterion** (`models/jepa.JEPA.criterion`): a·‖ẑ_sv − z_sv*‖² + b·‖ẑ_sig − z_sig*‖² at every level
   (`split.cost_sv_weight` a = 1, `split.cost_sig_weight` b = 0 by default; per-call override through the planner's
   info dict). All levels share the split, so it also holds when the hierarchical solver compares in the level above.

**Configs** (`h_jepa/config/train/`):
- `base/tmaze.yaml`: dataset `tmaze_cue_food_64` / `tmaze_cue_food_64_val` (whole val file), 2 loader workers,
  no pinned memory, batch 64 + gradient accumulation 2, final probing/decoding eval off, planning eval off (its task
  set is AntMaze; the T-maze and colour tests run separately).
- **A** `tmaze_split_l3.yaml`: split 32/352, top-3 floor λ = 10/384, slowness β = (1/10)/384, SIGReg 0.09 on z_sig,
  γ = 1e-3 ramped over 5000 steps on L2–L3, seed 0.
- **B** `tmaze_split_l3_nogamma.yaml`: A without the independence term.
- **C** `tmaze_split_l3_seed1.yaml`: A, seed 1.
- **D** `tmaze_svreg_l3.yaml`: `ant_hjepa_l3_svreg` (no split) on the T-maze data, seed 0.

**Smoke test, tried after the session ended (torch 2.7.1+cu128, CUDA OK on the RTX 5070 Ti, MuJoCo 3.14.0) — FAILS,
to debug tomorrow.** Data: the 80-episode pilot as train and the 20-episode pilot as val, in `$HJEPA_HOME\smoke`.
1. With the config as written: setup fails (`LinearWarmupCosineAnnealingLR missing warmup_steps/max_steps` after
   `Please call iter(combined_loader) first`, plus `OSError: [WinError 6] The handle is invalid`), i.e. the loader
   worker processes on Windows.
2. With `num_workers=0 loader.persistent_workers=false loader.prefetch_factor=null` it reaches training, then
   **CUDA out of memory at batch 64 (12 GB allocated)**. The released AntMaze config ran at batch 128 on this GPU
   (RESTORE.md), so first check whether the new code (two-head predictor, split losses, eigvalsh) or the T-maze
   settings cause it: try `tmaze_svreg_l3` (no split) with the same overrides, then batch 32.
3. The run also hit `DefaultCPUAllocator: not enough memory` / `WinError 1455 paging file too small` under
   `tools/capped.py --cap-gb 18`: the Job Object cap counts committed memory, and CUDA on Windows commits a lot.
   For GPU training, raise the cap (or run uncapped with one job at a time) and watch RAM.

Smoke command used (from `H-JEPA\h_jepa`, `HJEPA_HOME=$env:USERPROFILE\hjepa_home\smoke`):
`..\..\.venv-hjepa\Scripts\python.exe main_hjepa.py --config-name tmaze_split_l3 +trainer.max_steps=100 +trainer.limit_val_batches=2 trainer.max_epochs=1 num_workers=0 loader.persistent_workers=false loader.prefetch_factor=null`

**Not done in T6:**
- a passing 100-step smoke test (see above);
- the check that the T-maze env behaves the same under MuJoCo 3.14.0 (H-JEPA's pin) as under 4.1.0 (collector).

## End of session (section 8)

| task | result |
|---|---|
| Setup | done; no admin, so WSL2 replaced by a Job Object memory cap (`tools/capped.py`, 18 GB) |
| T1 env | PASS |
| T2 expert, G1 | PASS 20/21 |
| T3 videos, G2 | PASS |
| T4 collector, G3 | PASS (5.1 % eating windows); colour episodes capped at 600 steps (deviation) |
| T5 T-maze loop | PASS: each cue right from its 1st–2nd trial, late success 97 % |
| T5b colour game | PASS: commits to the true rule at trials 27–34 in 3/3 runs |
| T6 H-JEPA code + configs | written and pushed, **untested** |
| T7 DINO | not started |

**Peak RAM**: 0.95 GB per collector worker, 4.1 GB for 8 workers, under 4 GB for the System 2 runs. Worker count: 8.

**Tomorrow, in order** (a fresh Windows machine; follow Setup above):
1. Setup: Git, gh, Python 3.12 venv `.venv` (collector) and Python 3.11 venv `.venv-hjepa` (H-JEPA:
   `pip install -e ".[train,env]" --extra-index-url https://download.pytorch.org/whl/cu128` inside `H-JEPA/`, after
   cloning upstream at `BASE_COMMIT.txt`, `git apply ..\hjepa_changes\hjepa_modified_files.patch` and copying
   `hjepa_changes\new_files\h_jepa` into `H-JEPA\h_jepa`); expert into `$HJEPA_HOME\ogbench_experts\ant`.
2. **Before collecting**: decide the MuJoCo version (collect with the same version H-JEPA will evaluate with).
3. Collection: the commands in T4 (writes into `$HJEPA_HOME`).
4. Smoke test (100 steps), then run A:
   ```powershell
   cd H-JEPA\h_jepa
   ..\..\.venv-hjepa\Scripts\python.exe ..\..\tools\capped.py --cap-gb 18 -- ..\..\.venv-hjepa\Scripts\python.exe main_hjepa.py --config-name tmaze_split_l3 +trainer.max_steps=100
   ..\..\.venv-hjepa\Scripts\python.exe ..\..\tools\capped.py --cap-gb 18 -- ..\..\.venv-hjepa\Scripts\python.exe main_hjepa.py --config-name tmaze_split_l3
   ```
   Runs B, C, D on other machines: `--config-name tmaze_split_l3_nogamma`, `tmaze_split_l3_seed1`, `tmaze_svreg_l3`.

**Open problems**
- T6 code untested (smoke test first, tomorrow).
- MuJoCo 3.14 (H-JEPA) vs 4.1 (today's collector).
- η needs ≥ about 6 to change any choice (Beta variance ≤ 1/12); η = 1 does nothing.
- Expert flips: about 4 % of T-maze trials, more in the longer colour trials.
- `model_overview.png` was not among the downloaded files, so it is not in `docs/protocol/` yet.

**Next week (DINO, stage B)**: collector with `--size 224` (37.7 KB/frame, about 40 GB final for 3150 episodes,
80 GB during the merge); the head from T7 (not written); the DINOv2 ViT-S/14 weights.

**Notes on the design files**
- `psi_both.png` shows the balls under the ant at the arm ends; protocol 5b puts them 1 m beyond the arm-end cell. Check in T1.
- The start view in `psi_both.png` shows no cue; T1 must show it.
- Run sheet T2 says 21 episodes (7 per arm) but the pass mark is "≥ 18/20". Use ≥ 19/21 (same ~90 % bar) unless told otherwise.
