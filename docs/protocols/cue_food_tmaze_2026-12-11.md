<!-- Copied from docs/protocol/PROTOCOL_FINAL_cue_food_tmaze.md @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa). -->
# Final protocol: where / what / why / how in a cue–food T-maze for the ant

Final version, 11 Dec 2026. It replaces all earlier versions of this file.

**Scope now:** 64 px H-JEPA only, trained **light** (4.2b). DINO at 224 px (4.3) only if 64 px works and there is
compute. System 2 = the 8 Dec agents with normal counts; the only change is that outcomes come from vision. Kernels
and soft counts come later (5.6 says what to keep from the PDFs).

- **Goal:** a real legged ant (OGBench) plays **Friston's two games, as in the papers**, in one three-arm maze:
  - **T-maze** (Friston et al. 2015/2016): the agent starts at the junction (H). The cue is at the end of the centre
    arm (C). Food is in one of the side arms (A or B). The side arms are absorbing.
  - **Colour game** (three balls, hidden rule; Friston et al. 2025): one ball at the end of each arm.
- **World model:** a split-latent hierarchical JEPA learns *where* and *what* from 64 px pixels (H-JEPA ViT-tiny).
- **System 2:** **the 8 Dec discrete agents, unchanged** (`system2/friston_games/tmaze.py`, `tmaze2016.py`,
  `three_ball.py`), with their normal counts. **The only change: the outcomes they receive come from vision** (the
  world model's latent labels) instead of a game master. Kernels and latent event records come later.
- **System 1:** the hierarchical planner provides *how*: it walks to the place the agent chose.
- **Given by hand:** the preferences (log-preferences over outcomes, as in the papers) and the agents' structure
  (for example "the cue is about the food arm", or the 81-rule family). Everything the agents *learn* comes from
  latent records.

**[verified]** marks steps run on 10 Dec 2026 in a cloud container: Python 3.12, `ogbench`, `dm_control 1.0.53`,
MuJoCo 4.1.0, CPU rendering. Everything else is plan, checked by a gate before the next stage. Today's tasks are in
`MACHINE_RUNSHEET_2026-12-11.md`.

![The whole model](model_overview.png)

*Figure (`model_overview.png`, keep it next to this file):*
- *LEARN: the figure shows the later DINO encoder; for now the encoder is H-JEPA's ViT-tiny at 64 px. The split
  z = [z_sv | z_sig], the three levels l1–l3 (0.5 s, 1 s, 2 s) and the loss terms are the same.*
- *ACT: the game loop. The figure's System 2 text (event list, Dirichlet over arms, G) shows the direction; what
  runs now is section 5: the 8 Dec agent with outcomes from vision.*

---

## 0. Words used everywhere

| word | what it is | where it lives |
|---|---|---|
| **where** | the place, a smooth 2–3-D map | z_sv (geometry half of the latent), labels k_sv |
| **what** | content: walking, cue colour, food, eating, the grey "no food" ring, ball colours | z_sig (content half), labels k_sig |
| **why** | a link "cue-what → food-what at a where", learned by counting | System 2: the 8 Dec agents' Dirichlet counts, over symbols read from vision |
| **how** | a link "where-now → where*" made of actions | System 1: predictors + hierarchical planner |

where and what are **nodes** (states). why and how are **links** between them, never stored as states.

---

## 1. Simulator choice [verified]

- **dm_control:** installs and renders; has an ant, a rodent, mazes and a foraging example. Two problems:
  - its ant is a different robot (gear 75 vs 30, physics step 0.005 vs 0.02 s), and no walking policy ships with it;
  - `labmaze` has no wheel for Python 3.13 (wheels go up to 3.12).

  Kept for later.
- **OGBench (chosen):** the same ant as the AntMaze data. Its SAC directional expert walks this exact robot.
  The maze is a 0/1 grid, so a T-maze is a small subclass. Cue and food are visual-only geoms.

---

## 2. The environment

### 2.1 Layout: one three-arm ("ψ") maze, mapped onto Friston's four places [verified render]

Cameras use `mode="trackcom"` with a fixed world direction looking toward **+y**. `x = j·4 − 4`, `y = i·4 − 4`; one
cell is 4 m.

```
PMAP = [[1,1,1,1,1,1,1],     # i=0
        [1,1,1,0,1,1,1],     # i=1  stem bottom (1,3): extra start cell, training data only
        [1,1,1,0,1,1,1],     # i=2  stem
        [1,1,1,0,1,1,1],     # i=3  stem
        [1,0,0,0,0,0,1],     # i=4  junction (4,3) = H; arm ends (4,1) = A (left), (4,5) = B (right)
        [1,1,1,0,1,1,1],     # i=5  centre arm
        [1,1,1,0,1,1,1],     # i=6  centre arm end (6,3) = C
        [1,1,1,1,1,1,1]]
```

| Friston's place | here | T-maze game | colour game |
|---|---|---|---|
| H (centre, start) | junction (4,3) | start; "stay" = stay here | start |
| C (lower arm) | centre-arm end (6,3) | **the cue** | centre ball |
| A (left arm) | left-arm end (4,1) | food or no food; **absorbing** | left ball |
| B (right arm) | right-arm end (4,5) | food or no food; **absorbing** | right ball |

**[verified]** From the junction, all three arms are in view, but the arm ends are not. So the cue, the food and the
balls can only be seen by going there, as in the papers.

### 2.2 Camera [verified]

Add `<camera name="wide" pos="0 -5 10" xyaxes="1 0 0 0 2 1" mode="trackcom"/>` to the torso. OGBench's own
`back` camera is too close to see the junction.

What `wide` shows, at both 224 px and 64 px:
- the three arms, from the junction H;
- the cue, the food or a ball, only once the ant is at that arm's end.

Nothing at an arm end is visible from H. That's intended: to know, the agent must go and look.
OGBench's position-coloured floor gives a visual xy signal for z_sv.

### 2.3 Cue, food, "no food", balls [verified: geoms, alpha toggling]

Visual-only geoms (`contype=0 conaffinity=0`), so the physics and the expert are untouched. Toggle with
`model.geom_rgba[id, 3] = 1 or 0`. Use flat shapes for floor items: a sphere hid the ant.
- **Cue (a what), at C:** red disc (radius 1.0, `.9 .1 .1`) or amber box (1.4 × 1.4, `1.0 .65 0`). One per trial.
- **Food (a what), at A and B:** a flat **white** disc (`1 1 1`), radius 1.0. In the baited arm it shows with
  p = 0.98 (as in the papers).
- **No food (a what):** a **grey ring** flashing under the ant for 20 env steps when it reaches an arm with no food.
- **Balls (colour game), at A, C and B:** spheres `ball_<arm>_<colour>`, radius 0.6, colours red / green / blue,
  1 m beyond the arm-end cell centre.

### 2.4 Eating (implement, then check at gate G2)

In `step()` of the subclass:

```
if not eating and the food is shown and ||torso_xy − food_xy|| < 1.0:
    eating = True; eat_t = 0
if eating:
    action = zeros(8)                  # the ant stands; WRITE the zero action to the dataset
    food hue cycles, radius pulses 1.0 → 1.3; global light diffuse flashes (as envs/mouse/world.py _celebrate)
    eat_t += 1
    if eat_t == EAT_STEPS: hide the food; terminated = True
```

**EAT_STEPS = 40 env steps (4 s).** One env step is 0.1 s (0.02 s × frame skip 5).
- **30 would already work.** The upper encoders are per-frame MLPs, so any eating frame encodes up to l3, and
  at inference z³ is computed every l1 step. Training subsamples every 4th l1 step for l3, and 30 env steps
  (6 l1 steps) always contain at least 1 l3 sample.
- **40 is margin.** It's 8 l1 steps, which always contain 2 l3 samples, so l3 also learns "eating → still eating"
  (a stable goal state), and z³* averages more frames.

**Absorbing arms (T-maze game):** the ant "enters" A or B when it is within 1.0 m of the arm end for 2 l1 steps.
Then the outcome shows (eating 40 env steps, or the grey ring 20 env steps) and the episode ends. C and H are not
absorbing.

Info keys (for probes and the oracle runs only, never model inputs): `game`, `place` (H/C/A/B/none), `eating`,
`eat_phase`, `no_food`, `cue_id`, `context` (baited arm), `ball_colours`, `chosen_ball`, `outcome`, `xy`.

### 2.5 Pitfalls already found [verified]

- **Always reset with `options=dict(task_info=dict(init_ij=..., goal_ij=...))`, and override `set_tasks()`.**
  The subclass inherits from `maze_type='arena'` and swaps `maze_map` inside `update_tree`, and the arena's
  built-in tasks can place the ant inside a wall.
- **Headless rendering:** `MUJOCO_GL=egl`. Without a GPU, `apt-get install libegl1 libosmesa6`.
- **Seeds:** seed every episode and store the seed. OGBench's reset noise is not fully seeded.
- **Speed:** 224 px renders at about 100 fps per CPU process here. Collect with 8–16 parallel processes.

Verified starting code: appendix A1.

---

## 3. Data

### 3.1 The walking expert (gate G1)

The same OGBench ant expert as for AntMaze, in `$HJEPA_HOME/ogbench_experts/ant/`. If missing:
`wget -qO- https://rail.eecs.berkeley.edu/datasets/ogbench/experts.tar.gz | tar xz -C $HJEPA_HOME/ogbench_experts --strip-components=1 experts/ant`.
It needs `jax`, `flax` and `optax` (see `stable_worldmodel/envs/ogbench/sac_expert.py`).
Load it as `LocomazeExplorePolicy._load_actor` does, and drive it with your own loop:

```
direction = normalize(get_oracle_subgoal(xy, goal_xy)[0] − xy)      # BFS on maze_map, any 0/1 grid
agent_ob  = concat(get_ob(ob_type='states')[2:], direction)
action    = clip(actor(agent_ob, temperature=0) + N(0, σ), −1, 1)
```

**G1:** 20 episodes, σ = 0.2, from the start to an arm end.
- **Pass:** at least 18 reach the goal within 300 env steps, with torso z > 0.3 throughout (no flips).
- **If it fails:** diff the compiled model against plain `maze_type='arena'` (`opt.timestep`, gear, masses).

### 3.2 Episodes (one episode = one trial)

- **Start:** at the junction H (80 %) or the stem bottom (20 %, for variety), with OGBench reset noise.
- **Two kinds of episode, 50/50:**
  - **T-maze episodes:**
    - cue at C: red or amber, 50/50;
    - baited arm A or B, 50/50, chosen **independently of the cue** (the cue → arm rule exists only in the test);
    - the expert visits 0–2 places among {C, H} (looking), then enters A or B;
    - the outcome shows (food with p = 0.98 in the baited arm, else the grey ring) and the episode ends.
  - **Colour-game episodes:**
    - random ball colours at A, C and B;
    - the expert looks at 1–3 balls, then touches one;
    - the outcome is correct with probability 1/3, **independent of the rule** (food + eating, or the grey ring);
    - the episode ends at the outcome.
- **Noise:** σ = 0.2 in 80 % of episodes, 0.5 in 20 %. **End:** at the outcome, or after 400 env steps.
- **Size:** 3000 train + 150 validation episodes in total (about 0.6 M frames). Split by episode, never by frame.

**G3:**
- at least 3 % of l1 training windows (8 model steps) contain eating, and at least 2 % contain the grey ring;
- KB per frame has been measured on the pilot.

### 3.3 Files: H-JEPA's dataset keys

H-JEPA's AntMaze loader reads `pixels`, `action`, `xy`, `qpos`, `qvel`, and builds `proprio = qpos[2:] ‖ qvel`
(27 numbers, no xy). Use exactly these key names (`action`, singular), plus `ep_offset`, `ep_len` and the info keys.

Write `tmaze_cue_food_64` with `pixels` at 64 px. (`--size 224` stays in the collector for later; don't collect it
now.)

Store `action` as the action actually applied (zeros while eating). Measure KB per frame on the pilot before the
full run.

**G2 (before the full run):** 5 episodes as videos at 224 and 64 px (T-maze: red + baited A, amber + baited B, a
wrong arm; colour game: one correct, one wrong). Check, and look at the frames yourself:
- the cue is visible at C, and not from H;
- the food and the grey ring are visible at the arm end;
- eating is obvious at 64 px;
- the ant stands still while eating;
- the stored actions are zeros while eating.

---

## 4. World model

### 4.1 Shared design (both stages)

z = [z_sv | z_sig], D = 384: z_sv is 32 dims (where), z_sig is 352 (what).
Random init, no warm start, no stop-gradient, no EMA.

**Hierarchy** (H-JEPA AntMaze config; checked in the code):
- **l1:** one step = 5 env steps = 0.5 s; the predictor has 3 steps of history.
- **l2 and l3:** stride 2 each (1 s and 2 s per step).
- **Upper encoders E₂ and E₃:** MLPs on **one** lower latent (`window_size: 1`).
- **Macro-action encoders A₂ and A₃:** read **3 consecutive** lower latents (stride + 1) and output a 4-dim
  macro-action.
- At inference, z², z³ are computed from the current z¹ every l1 step.

**Predictor at each level, two heads:**
- ẑ_sv = z_sv + c ⊙ f_sv(z, a), gated residual with c₀ = 0.1;
- ẑ_sig = f_sig(z, a), a plain head. Try a gate with c₀ = 1.0 only later.

**Loss** (each level; total = l1 + l2 + l3, plus the anchor in stage B):

```
‖ẑ_sv − z_sv‖² + ‖ẑ_sig − z_sig‖²                         prediction (targets from the same encoder, gradient flows)
+ λ · ⅓ Σ_{i=1..3} relu(1 − √e_i)²                        e_i = top-3 eigenvalues of Cov(z_sv), fp32; needs B·T > 32
+ β · ‖z_sv,t+1 − z_sv,t‖²                                slow
+ 0.09 · SIGReg(z_sig)                                     two-sided; keeps content alive
+ γ(step) · KL(p(z_sv, z_sig) ‖ p(z_sv) p(z_sig))          l2 and l3 only, ramped from 0
      Gaussian form: ½[log det Σ_sv + log det Σ_sig − log det Σ]
      cheaper alternative: ‖Cov(z_sv, z_sig)‖_F²  (start with this; KL or HSIC if dependence remains)
```

Keep γ small: some useful facts are where × what conjunctions ("food is in the left arm").

**Code changes to H-JEPA** (none of these are in git yet):
1. **Slicing:** the SVReg top-k floor and the slow term act on the z_sv slice; SIGReg acts on the z_sig slice.
   The top-k code is in appendix A2.
2. **Two-head predictor:** a gated head for sv, a plain head for sig.
3. **Independence term:** Cov/KL on levels 2–3 with a γ ramp.
4. **Planner criterion:** split into a·‖ẑ_sv − z_sv*‖² + b·‖ẑ_sig − z_sig*‖², at every level
   (`hierarchical_solver.py`; the comparisons happen in the space of the level above).

### 4.2 Stage A: H-JEPA ViT-tiny at 64 px (the only training for now)

Train on `tmaze_cue_food_64`. **This is the whole training plan until it works.** DINO (4.3) waits until 64 px
passes G4 and there is compute to spare.

**G4 gate:**
- top-3 std of z_sv ≥ 1;
- xy probe R² ≥ 0.9 from z_sv;
- PR(z_sig) > 3;
- linear probe from z_sig for walk / red / amber / food / grey ring / ball red / green / blue, each ≥ 0.9;
- k-means on z_sig lines up with those situations, and k-means on z_sv with H / C / A / B;
- upper-level probes: z_sig weak for xy, z_sv weak for cue/food.

Check at step ~2000 and stop early if PR(z_sig) is about 3.

### 4.2b Light training (must: yesterday's run crashed the machine)

The crash was host RAM, not GPU memory: a GPU out-of-memory is only an error, while host RAM running out freezes
Windows. Everything below keeps host RAM low and makes a crash cheap.

**Data loading** (where the host RAM goes):
- `num_workers: 2` (the AntMaze config has 6), `persistent_workers: true`, `pin_memory: false`;
- read frames lazily from the H5 file per sample;
- `keys_to_cache` = only the small arrays (`action`, `xy`, `qpos`, `qvel`). **Never cache `pixels`.**

**Compute:**
- bf16 autocast (H-JEPA default), with the top-3 eigenvalues in fp32;
- if GPU memory is short: half the batch + gradient accumulation 2 (same training);
- `torch.compile` off (compile can spike memory).

**Evaluation off during training:**
- `planning_eval.enabled: false` and `final_probing_decoding_eval.enabled: false`;
- `trainer.limit_val_batches` small (e.g. 20);
- probes and planning run **afterwards**, as separate jobs, in chunks.

**Measure before the real run:**
- a 300-step smoke run, recording peak host RAM (`psutil`) and GPU memory;
- the full run starts only if peak host RAM is under 60 % of the machine.

**Hard cap and saving:**
- run inside WSL2 with `.wslconfig` `memory = 60 % of RAM` (an overflow kills only WSL, not Windows);
- one heavy job at a time: never collect data and train together;
- checkpoints every 1000 steps (`resume_every_n_steps`) to **persistent storage**;
- metrics and logs pushed to git every 2 hours.

**If it is still too heavy, shrink in this order:**
1. fewer episodes: 1500 first (≈ 0.3 M frames), the rest later;
2. a shorter predictor history (3 → 2);
3. level 3 off for a first run (2 levels), then add it back.

### 4.3 Stage B: DINOv2 at 224 px (later, only if 64 px works and compute allows)

Not part of the current plan. Kept here so nothing is lost:
- DINOv2 ViT-S/14, blocks 1–10 frozen, blocks 11–12 trainable at lr 1e-5 after a 5k warm-up;
- anchor λₐ‖f_θ − f₀‖² (λₐ = 0.1); refreeze if PR drops > 30 %;
- head: 2 transformer blocks over patch tokens + proprio token, 4 "where" and 4 "what" cross-attention queries →
  z_sv (32), z_sig (352), no LayerNorm on the outputs;
- needs the collector at `--size 224` (about 197 KB of DINO tokens per frame if cached, so run DINO live).

---

## 5. System 2: the 8 Dec discrete agents, with outcomes from vision

The decision-making is **not** re-implemented. The agents from 8 Dec (`system2/friston_games/`, on GitHub branches
`tmaze-games-2026-12-08` and `antmaze-resnet-2026-12-09`) stay exactly as they are:
- `tmaze2016.py`: the 2016 paper's agent;
- `tmaze.py`: the general T-maze agent, with the cue known or learned, and optional sophisticated learning;
- `three_ball.py`: the 2025 colour game, 81 rules, commit at 16 nats.

They are already exact replications of the papers, with their own expected free energy (risk + ambiguity, novelty
or model information gain, policy depth, γ, α) and their own counting. One thing around them changes: perception.

### 5.1 Perception replaces the game master

On 8 Dec a game master handed the agents symbols (`world_outcome`, `feedback_of`). Now every symbol is read from the
world model's latent labels. Codebooks are fit on training z¹; a label counts only after holding for 2 consecutive
l1 steps (debounce).

| what the agent receives | 8 Dec (game master) | now (perception) |
|---|---|---|
| where the ant is (H, C, A, B) | the walker's report | k_sv: nearest z_sv place centroid, mapped to H/C/A/B |
| T-maze cue (none / red / amber) | `1 + ctx` at C | k_sig at C: which cue cluster |
| reward (none / food / no food) | sampled from the context | k_sig at the arm: eating → food, grey ring → no food |
| colour-game visual (none / red / green / blue) | the true colour of the looked-at ball | k_sig at that arm: which ball-colour cluster |
| colour-game feedback (none / correct / incorrect) | `feedback_of(rule, …)` | k_sig: eating → correct, grey ring → incorrect |

**Choosing in the colour game:** the agent's action "choose colour X" (paper: report the criterion ball's colour)
becomes "walk to the ball the agent believes is colour X and touch it". Correct means the touched ball has the
criterion ball's colour.

### 5.2 Learning: the agents' own counts, unchanged (kernel later)

The agents learn exactly as on 8 Dec. `play_trial` updates their Dirichlet counts at the end of each trial:
- T-maze: `a` (what the cue means) and `d` (context prior), weighted by the end-of-trial context belief;
- colour game: the feedback counts that score the 81 rules.

**The only difference: the symbols they count come from vision** (5.1), not from the game master. No event records
and no kernels for now.

**Later (not part of this protocol run):** replace the counters with a list of latent event records and kernel sums
(hard kernels reproduce these counts exactly; soft kernels generalise). Design notes are kept separately.

### 5.3 How: walking to the chosen place

Each agent action is "go to place j ∈ {H, C, A, B}". The **walker** turns it into actions:
- **today (oracle runs):** the OGBench expert with BFS directions;
- **tomorrow:** the H-JEPA planner, with the goal z³*_j = mean z³ of training frames whose l1 label is place j
  (top level only; l2 and l1 follow subgoals).

The walker reports where the ant actually arrived (k_sv). A failed walk gives the agent another decision, exactly as
`play_trial` already does.

### 5.4 Gate G5: vision must give the agents the same symbols

Run both versions on **the same trial schedule, the same contexts, the same random seeds**:
- **D:** the 8 Dec `play_trial`, with symbols from the env info (the game master);
- **V:** the same `play_trial`, with symbols from the perception module (5.1).

| when | V's labels from | pass |
|---|---|---|
| today (T5) | the env info routed through the perception module (place from `xy`, the cue / food / ring / ball from the info keys, with the 2-step debounce) | **bit-identical** to D: every trial's beliefs, G, action probabilities and choices, and the final counts (`a`, `d`, the 81-rule log posterior, the commit trial) |
| after training | the world model's k_sv and k_sig | per-step label accuracy ≥ 98 %; choices agree with D on ≥ 95 % of decisions; every difference traced to a wrong label |

### 5.5 The test runs (compare with the 8 Dec results in `results/friston_games/R0`)

**T-maze:**
- the agent variants of R0: cue known (`tmaze_known`), cue learned (`tmaze_learn`), cue learned with sophisticated
  learning (`tmaze_learn_soph`), context learning (`tmaze2016`, `tmaze_dlearn`);
- schedules: `fig4` (32 trials), `reversal` (64 trials), random;
- **measure:**
  - cue-first rate;
  - food rate;
  - the trial from which it always looks at the cue first (learned-cue variants);
  - adaptation after the reversal;
  - the failure reason per trial (wrong arm, walk failed, flipped).

**Colour game:**
- `threeball_full` (and the R0 ablations), 60 trials, new random colours each trial;
- **measure:**
  - accuracy;
  - the commit trial, and whether the committed rule is the true one (rule 65: centre ball; red → left,
    green → centre, blue → right);
  - how often it looks at the centre ball before choosing.

**Expected:** with correct labels, the same numbers as R0 (that is G5). With learned labels, close to R0; any gap
is explained by label errors or failed walks, logged per trial.

### 5.6 The two PDFs ("Exact" and "Soft latent"): what we keep, what we correct

They were checked against Friston's process theory and the 8 Dec code. **Don't implement them as written.** Use
the 8 Dec agents (today) and these corrections (later, for the soft version).

| item in the PDFs | verdict | what to do |
|---|---|---|
| Ā = a / a₀ (expected likelihood) | ✔ | keep |
| G = − epistemic − novelty − pragmatic | ✔ Friston's form | keep; the 8 Dec agents already compute it |
| novelty = ½ Σ (1/a − 1/a₀) | ✔ Friston's W term (SPM `spm_wnorm`) | keep |
| P(π) = softmax(−γG + ln E) | ✔ | keep (plus action precision α as in the code) |
| state update with Ā | ✘ for learning | Friston uses exp(ψ(a) − ψ(a₀)) when A is learned; use whatever the 8 Dec code uses |
| **context = "which single edge is active"** over all edge families (PDF 1, eq. 1) | ✘ | the context is a **per-trial state** (which arm is baited), with prior D and counts d; stable links (what the cue means) are **parameters** (A counts a); rule families go in a model space (three-ball game) |
| A for content → content edges | ✘ undefined | each edge must say what is observed at each place; with the fix above this disappears |
| D and the context transition | ✘ missing | add D (learned d), identity within a trial, reset between trials |
| bilinear likelihood Σ w^sig w^sv Ā (PDF 2, eq. 2) | ✔ as a soft assignment | fine for Bayes over the context (only ratios matter); assumes the where and what weights are independent |
| soft counts summed over **every** step τ (PDF 2, eq. 4) | ✘ | count only at **events** (arrival at a place, debounced), as the agents do; summing every step lets walking frames and long trials dominate |
| place-transition counts b (PDF 2, eq. 5) | not needed now | the agents use known moves (B); the walker reports where it arrived |
| ln P(o\|C) from the distance to the eating latent (PDF 2, eq. 8) | design choice | keep the papers' table (+3 / −3) for G5; the distance form is for later |
| "mass-conserving: exactly η per step" | ✔ arithmetic | but see the events-only correction above |

---

## 6. Order and gates (stop at the first failed gate and report)

| # | step | gate |
|---|---|---|
| 1 | env subclass: ψ map, H/C/A/B, cue at C, food + grey ring, absorbing arms, balls, wide camera | screenshots; **G2** videos |
| 2 | expert walks to every place | **G1** |
| 3 | pilot of 50 episodes → full 3000 + 150 | **G3**, KB per frame |
| 4 | the 8 Dec agents with outcomes through the perception module (oracle labels) | **G5** bit-identical |
| 5 | stage A, 64 px, light (4.2b) | smoke run: peak host RAM < 60 %; then **G4** |
| 6 | stage B, DINO 224 | **only if** 5 passed and compute allows |
| 7 | both games with labels from the world model and the H-JEPA planner | G5 (learned) + R0 comparison |
| later | latent event records + kernels instead of counters | hard kernels = these counts; then soft |

---

## Appendix A1: verified env subclass (rendering)

A1 shows the first verified version (a T-only map, green food, the cue at the start). Build the final env from 2.1–2.4:
**PMAP** (three arms), start at H, **the cue at C**, **white food** at A and B, the **grey ring**, the balls
`ball_<arm>_<colour>` (radius 0.6, 1 m beyond the arm-end cell centre), and **absorbing A and B**. All objects are
alpha-toggled the same way. The three-arm render with balls was verified the same day.

```python
import os, numpy as np, mujoco
os.environ.setdefault("MUJOCO_GL", "egl")
import xml.etree.ElementTree as ET
from ogbench.locomaze.maze import make_maze_env

TMAP = [[1,1,1,1,1,1,1],
        [1,1,1,0,1,1,1],
        [1,1,1,0,1,1,1],
        [1,1,1,0,1,1,1],
        [1,0,0,0,0,0,1],
        [1,1,1,1,1,1,1]]
U = 4.0
ij2xy = lambda i, j: (j * U - 4, i * U - 4)
Base = type(make_maze_env('ant', 'maze', maze_type='arena', ob_type='pixels', width=64, height=64, camera_name='back'))

class TMazeEnv(Base):
    def update_tree(self, tree):
        self.maze_map = np.array(TMAP)
        super().update_tree(tree)
        wb = tree.find('.//worldbody')
        torso = tree.find('.//body[@name="torso"]')
        ET.SubElement(torso, 'camera', name='wide', pos='0 -5 10', xyaxes='1 0 0 0 2 1', mode='trackcom')
        sx, sy = ij2xy(1, 3)
        ET.SubElement(wb, 'geom', name='cue', type='cylinder', size='1.0 .02', pos=f'{sx} {sy+1.8} .02',
                      rgba='.9 .1 .1 1', contype='0', conaffinity='0')
        for k, (i, j) in enumerate([(4, 1), (4, 5)]):
            x, y = ij2xy(i, j)
            ET.SubElement(wb, 'geom', name=f'food_{k}', type='cylinder', size='1.0 .03', pos=f'{x} {y} .03',
                          rgba='.1 .8 .1 1', contype='0', conaffinity='0')

env = TMazeEnv(maze_type='arena', ob_type='pixels', width=224, height=224, camera_name='wide')
ob, info = env.reset(seed=0, options=dict(task_info=dict(init_ij=(1, 3), goal_ij=(4, 1))))
u = env.unwrapped if hasattr(env, 'unwrapped') else env
u.model.geom_rgba[u.model.geom('food_1').id, 3] = 0.0     # food only in the left arm this trial
u.set_xy(np.array(ij2xy(4, 3))); mujoco.mj_forward(u.model, u.data)
img = u.render()                                          # (224, 224, 3)
```

Still to add:
- the PMAP and the H/C/A/B places;
- the cue at C (red disc + amber box);
- the grey ring;
- the balls;
- the `set_tasks()` override;
- `reset(seed, game, ...)`;
- the eating, no-food and absorbing logic in `step()`.

## Appendix A2: top-k floor (H-JEPA `loss.py`, class `SVReg`)

```python
def __init__(self, num_proj=256, floor=1.0, top=0):
    super().__init__()
    self.num_proj, self.floor, self.top = int(num_proj), float(floor), int(top)

def forward(self, z):                      # pass the z_sv slice only, with top=3
    z = z.reshape(-1, z.size(-1)).float()
    if self.top > 0:                       # needs batch*time > dim; fp32 (training runs in bf16)
        with torch.autocast(device_type=z.device.type, enabled=False):
            zc = z - z.mean(0)
            cov = zc.T @ zc / (z.size(0) - 1)
            ev = torch.linalg.eigvalsh(cov + 1e-6 * torch.eye(cov.size(0), device=z.device))[-self.top:]
            return F.relu(self.floor - ev.clamp(min=0).sqrt()).square().mean()
    ...                                    # sliced version as before
```

In `hjepa_utils.py`: `SVReg(int(cfg.svreg.get("num_proj", 256)), float(cfg.svreg.get("floor", 1.0)), int(cfg.svreg.get("top", 0)))`.
