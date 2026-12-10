# Final protocol: where / what / why / how in a cue–food T-maze for the ant

Final version, 10 Dec 2026. It replaces `PROTOCOL_cue_food_tmaze_env.md`.

- **Goal:** a real legged ant (OGBench) plays two games in one three-arm maze. In the **T-maze game**, a cue (red or
  amber) says which arm has food. In the **colour game** (three balls, hidden rule; Friston et al. 2025), the colour
  of the centre ball says which ball is correct.
- **World model:** a split-latent hierarchical JEPA learns *where* and *what*.
- **System 2:** learns *why* (which cue predicts food where) from an event list.
- **System 1:** the hierarchical planner provides *how* (the actions that get there).
- **Only hand-given thing:** the preference C for the food.

**[verified]** marks steps run on 10 Dec 2026 in a cloud container: Python 3.12, `ogbench`, `dm_control 1.0.53`,
MuJoCo 4.1.0, CPU rendering. Everything else is plan, checked by a gate before the next stage. Today's preparation
tasks are in `TODAY_prep_tasks.md`.

![The whole model](model_overview.png)

*Figure (`model_overview.png`, keep it next to this file):*
- *LEARN: DINOv2 (blocks 1–10 frozen, 11–12 trainable) feeds a head with separate "where" and "what" queries,
  giving z = [z_sv | z_sig]. Three levels run at 0.5 s, 1 s and 2 s; the loss terms are on the right.*
- *ACT: perceive → label → why → choose → how → act, every 0.5 s, with all weights frozen.*

---

## 0. Words used everywhere

| word | what it is | where it lives |
|---|---|---|
| **where** | the place, a smooth 2–3-D map | z_sv (geometry half of the latent), labels k_sv |
| **what** | content: walking, the cue colour, food, eating | z_sig (content half), labels k_sig |
| **why** | a link "cue-what → food-what at a where", learned by counting | System 2 event list + Beta beliefs + C |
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

### 2.1 Layout: one three-arm ("ψ") maze for both games [verified]

Cameras use `mode="trackcom"` with a fixed world direction looking toward **+y**, so the ant walks toward +y.
`x = j·4 − 4`, `y = i·4 − 4`; one cell is 4 m.

```
PMAP = [[1,1,1,1,1,1,1],     # i=0
        [1,1,1,0,1,1,1],     # i=1  start (1,3); T-maze cue 1.8 m ahead of the start
        [1,1,1,0,1,1,1],     # i=2  stem
        [1,1,1,0,1,1,1],     # i=3  stem
        [1,0,0,0,0,0,1],     # i=4  junction (4,3); arm ends (4,1) left, (4,5) right
        [1,1,1,0,1,1,1],     # i=5  centre arm
        [1,1,1,0,1,1,1],     # i=6  centre arm end (6,3)
        [1,1,1,1,1,1,1]]
```

- **T-maze game:** uses the left and right arms; the centre arm is empty.
- **Colour game:** one ball at the end of each arm.

**[verified]** From the junction all three arms are in view, and at each arm end the ball's colour is clear at
224 px and at 64 px.

### 2.2 Camera [verified]

Add `<camera name="wide" pos="0 -5 10" xyaxes="1 0 0 0 2 1" mode="trackcom"/>` to the torso. OGBench's own
`back` camera is too close to see the junction.

What `wide` shows, at both 224 px and 64 px:
- the cue, from the start;
- the junction, from the middle of the stem;
- the food, at the arm end.

The food is **not** visible from the junction. That's intended: the arm choice must come from System 2's memory.
OGBench's position-coloured floor gives a visual xy signal for z_sv.

### 2.3 Cue and food [verified: geoms, alpha toggling]

Visual-only geoms (`contype=0 conaffinity=0`), so the physics and the expert are untouched.
- **Cue (a what):**
  - red: disc of radius 1.0, colour `.9 .1 .1`;
  - amber: box 1.4 × 1.4, colour `1.0 .65 0`.

  Both centred 1.8 m ahead of the start. Show exactly one per episode.
- **Food (a what):** a flat **white** disc (`1 1 1`), radius 1.0, at each arm end. Show at most one per episode.
  It's white so it can't be confused with the green ball.
- Toggle with `model.geom_rgba[id, 3] = 1 or 0`. A sphere hid the ant, so use flat shapes.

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
- **30 would already work.** The upper encoders are per-frame MLPs, so any eating frame encodes up to L3, and
  at inference z³ is computed every L1 step. Training subsamples every 4th L1 step for L3, and 30 env steps
  (6 L1 steps) always contain at least 1 L3 sample.
- **40 is margin.** It's 8 L1 steps, which always contain 2 L3 samples, so L3 also learns "eating → still eating"
  (a stable goal state), and z³* averages more frames.

Info keys (for probes only, never model inputs): `eating`, `eat_phase`, `cue_id`, `food_arm`, `xy`.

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

- **Start:** reset at (1,3) with OGBench reset noise.
- **Cue:** red or amber, 50/50.
- **Food:** in 70 % of episodes, in one arm chosen **independently of the cue**; in 30 %, no food. The cue → arm rule
  exists only in the test.
- **Expert goals:** 1–2 random waypoints (start, stem middle, junction, an arm end), then an arm end. This gives
  varied walking, wrong-arm visits and turning back.
- **Noise:** σ = 0.2 in 80 % of episodes, 0.5 in 20 %.
- **End:** eating (2.4), or 400 env steps.
- **Two kinds of episode, 50/50:**
  - **T-maze episodes:** as above.
  - **Colour-game episodes (5b):** random ball colours; the expert looks at 1–3 balls, then chooses one. The outcome
    is correct with probability 1/3, independent of the rule (food + eating, or the "wrong" ring). The episode ends
    at the outcome.
- **Size:** 3000 train + 150 validation episodes in total (about 0.6 M frames). Split by episode, never by frame.

**G3:**
- at least 3 % of L1 training windows (8 model steps) contain eating (expected about 7 %);
- KB per frame has been measured on the pilot.

### 3.3 Files: H-JEPA's dataset keys

H-JEPA's AntMaze loader reads `pixels`, `action`, `xy`, `qpos`, `qvel`, and builds `proprio = qpos[2:] ‖ qvel`
(27 numbers, no xy). Use exactly these key names (`action`, singular), plus `ep_offset`, `ep_len` and the info keys.

Write two datasets with the same rows:
- `tmaze_cue_food_64` with `pixels` at 64 px, for stage A;
- `tmaze_cue_food_224` with `pixels` at 224 px, for stage B.

Store `action` as the action actually applied (zeros while eating). Measure KB per frame on the pilot before the
full run.

**G2 (before the full run):** 3 episodes as videos at 224 and 64 px. Check, and look at the frames yourself:
- both cue colours/shapes are visible at the start;
- food is visible at the arm end;
- eating is obvious at 64 px;
- the ant stands still while eating;
- the stored actions are zeros while eating.

---

## 4. World model

### 4.1 Shared design (both stages)

z = [z_sv | z_sig], D = 384: z_sv is 32 dims (where), z_sig is 352 (what).
Random init, no warm start, no stop-gradient, no EMA.

**Hierarchy** (H-JEPA AntMaze config; checked in the code):
- **L1:** one step = 5 env steps = 0.5 s; the predictor has 3 steps of history.
- **L2 and L3:** stride 2 each (1 s and 2 s per step).
- **Upper encoders E₂ and E₃:** MLPs on **one** lower latent (`window_size: 1`).
- **Macro-action encoders A₂ and A₃:** read **3 consecutive** lower latents (stride + 1) and output a 4-dim
  macro-action.
- At inference, z², z³ are computed from the current z¹ every L1 step.

**Predictor at each level, two heads:**
- ẑ_sv = z_sv + c ⊙ f_sv(z, a), gated residual with c₀ = 0.1;
- ẑ_sig = f_sig(z, a), a plain head. Try a gate with c₀ = 1.0 only later.

**Loss** (each level; total = L1 + L2 + L3, plus the anchor in stage B):

```
‖ẑ_sv − z_sv‖² + ‖ẑ_sig − z_sig‖²                         prediction (targets from the same encoder, gradient flows)
+ λ · ⅓ Σ_{i=1..3} relu(1 − √e_i)²                        e_i = top-3 eigenvalues of Cov(z_sv), fp32; needs B·T > 32
+ β · ‖z_sv,t+1 − z_sv,t‖²                                slow
+ 0.09 · SIGReg(z_sig)                                     two-sided; keeps content alive
+ γ(step) · KL(p(z_sv, z_sig) ‖ p(z_sv) p(z_sig))          L2 and L3 only, ramped from 0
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

### 4.2 Stage A: H-JEPA ViT-tiny at 64 px

Train on `tmaze_cue_food_64`. This is the de-risk stage, using a pipeline we already know.

**G4 gate:**
- top-3 std of z_sv ≥ 1;
- xy probe R² ≥ 0.9 from z_sv;
- PR(z_sig) > 3;
- linear probe from z_sig for walk / red / amber / eat, each ≥ 0.9;
- k-means clusters on z_sig line up with those 4 situations;
- upper-level probes: z_sig weak for xy, z_sv weak for cue/eat.

Check at step ~2000 and stop early if the PR is about 3.

### 4.3 Stage B: DINOv2 at 224 px, last 2 blocks unfrozen, split head

**DINOv2 ViT-S/14:**
- blocks 1–10 frozen and run under no_grad;
- blocks 11–12 and the final norm trainable.

**Drift guards:**
- 5k warm-up steps with DINO fully frozen;
- learning rate 1e-5 on the unfrozen blocks, weight decay 0.05;
- anchor λₐ‖f_θ − f₀‖² on the outputs of blocks 11–12 (λₐ = 0.1);
- if the PR of DINO's output tokens drops more than 30 %, refreeze.

Run DINO live; caching would take about 120 GB.

**Head** (replaces the level-1 ViT-tiny; L2 and L3 are unchanged):

```
X  = 256 patch tokens ‖ CLS ‖ proprio token  (proprio MLP 27→128→384) + type embedding
X  = 2 × transformer block (384, 6 heads, pre-LN)
z_sv  = MLP(flatten(CrossAttn(Q_sv ∈ R^{4×384}, X)))  → 32     (where queries)
z_sig = MLP(flatten(CrossAttn(Q_sig ∈ R^{4×384}, X))) → 352    (what queries)
no LayerNorm on the outputs
```

**G4 gate,** plus a comparison of stage A vs B-frozen vs B-unfrozen on the same probes.

---

## 5. System 2 and the T-maze test

### 5.1 Labels (nodes)

Codebooks are fit on training **z¹**:
- `k_sv = argmin_k ‖z¹_sv − μ_sv,k‖` gives the **where**;
- `k_sig = argmin_j ‖z¹_sig − μ_sig,j‖` gives the **what**.

Check that the k_sig clusters line up with walk / red / amber / eat. Don't add noise to z.

**Debounce:** a label counts only after holding for **2 consecutive L1 steps**. This applies to the cue, to entering
a where, and to eating. For eating, use the k_sv of the first of the two steps.

### 5.2 Why-links: an event list, not counters

```
memory = []                                         # a LIST of records (never a set of z values)
on trial end:
    memory.append(dict(id=trial, cue=z_sig at the debounced cue,
                       seen=[z_sv at each debounced where reached],    # each where once per trial
                       food=z_sv where eating started, or None))       # at most once: eating ends the trial
belief(cue c, where p):
    w_r = K_sig(r.cue, c)
    m   = Σ_r w_r · max_j K_sv(r.seen[j], p)        # trials that reached p
    n   = Σ_r w_r · K_sv(r.food, p)                 # trials that ate at p
    return Beta(1 + n, 1 + m − n)
G(p) = − C · E[p] − η · Var[p]                      # why go: pragmatic + epistemic
p*   = argmin_p G(p)   over candidate wheres (z_sv centroids)
```

- **Hard kernels first:** K = 1 for the same codebook cell, else 0. This reproduces the counters n[c,k], m[c,k]
  exactly; check it against a hand count.
- **Then soft kernels:** Gaussian, σ_sv = median spread of z_sv within one maze cell, σ_sig = spread within one cue
  colour. Ablate σ × 0.5 and × 2.
- **Why no noise is needed:** identical z's from two trials are two records and count twice.

### 5.3 Goal: top level only

**z³* = mean of z³ over training frames whose L1 labels are k_sv = p* and k_sig = eat.** Precompute it for every place.
- The L3 planner gets z³* with the split cost a·‖ẑ_sv − z_sv*‖² + b·‖ẑ_sig − z_sig*‖² (b small or 0).
- L2 and L1 only follow subgoals from the level above.
- Never use a level-1 centroid as the L3 goal: it comes from a different space.

### 5.4 How-links: the planner

H-JEPA's gradient-descent planner (eval config `ant_l3`; L3 uses 400 samples):
- **L3:** rolls out P₃ from z³ₜ and compares with z³*.
- **L2:** rolls out P₂, encodes up with E₃, and compares with the L3 subgoal.
- **L1:** rolls out P₁, encodes up with E₂, and compares with the L2 subgoal.

Execute the first action (5 env steps) and replan every L1 step.

### 5.5 The test

- **Rule:** red → food in the left arm, amber → right arm. Deterministic first, then 80/20.
- **Trials:** 40 (20 per cue, random order), with an empty memory at the start. A trial ends at eating or after
  600 env steps.
- **Measure:**
  - success per trial;
  - for each cue, the trial after which the first arm entered is always correct;
  - the failure reason for each trial: wrong arm, planner did not arrive, or flipped.
- **Expected:** about 50 % success early for each cue, then near 100 %.
- **Baselines:**
  - η = 0;
  - b = 0 vs b > 0;
  - hard vs soft kernels;
  - random arm choice.

---

## 5b. The colour game (three balls, hidden rule): same loop, plus priors

This game is played in the same maze, with the same world model and the same loop. Only System 2 changes: it gets a
**prior over rules** (a hypothesis space) instead of learning each why-link from scratch.

**Env** (verified render: `ball_<arm>_<colour>` spheres, radius 0.6, alpha-toggled):
- Each trial, the three balls (left, centre, right) get independent random colours from {red, green, blue}.
- Each ball sits 1 m beyond its arm-end cell centre, so the ant sees it ahead instead of standing on it.
- **Choosing a ball** = walking to it and staying within 1.0 m for 2 L1 steps.
  - **correct:** white food appears and eating follows (2.4), a "what = food";
  - **wrong:** a grey ring flashes under the ant for 20 env steps, a "what = wrong";
  - the trial ends either way.
- **True rule** (the paper's rule 65): the context ball is the centre one; red → left, green → centre, blue → right.

**Training data:** colour-game episodes are part of tomorrow's dataset (3.2). There the outcome of a choice is
random (correct with probability 1/3), **independent of the rule**, so the world model learns what balls, food and
"wrong" look like, but not the rule. The rule exists only in the test.

**System 2 with priors** (reuse the logic of `system2/friston_games/three_ball.py`, on the 8–9 Dec branches):
- **Hypotheses:** 81 rules = 3 possible context balls × 3³ maps from colour to the correct ball. Uniform prior.
- **Event list:** one record per trial: the colour label seen at each ball (k_sig from z¹ at that where; soft
  kernel weights later), the chosen where, and the feedback what (food or wrong).
- **Evidence:** log p(records | rule) for every rule, summed over records. The posterior over rules is that evidence
  plus the log prior.
- **Before committing:**
  - flat preferences;
  - actions chosen by expected information gain about the rule (go and look at the balls whose colours are still
    unknown);
  - then choose a ball.
- **Commit** when the best rule's log odds pass **16 nats** (paper). From then on, use preferences (0, +2, −6) nats
  for (none, correct, wrong) and pick the ball the rule says.
- **Hard labels first** (codebook cells), then soft kernels, as in 5.2.

**Test:**
- 60 trials, new random colours each trial, empty event list at the start.
- **Measure:**
  - accuracy per trial;
  - the trial at which it commits, and whether the committed rule is the true one;
  - how often it looks at the centre (context) ball before choosing.
- **Baselines:**
  - no prior (pure counting over colour × ball pairs);
  - the 8 Dec discrete agent with symbols (v1 game master) as the upper bound.

---

## 6. Order and gates (stop at the first failed gate and report)

| # | step | gate |
|---|---|---|
| 1 | env subclass, both cues, food, eating, cameras | screenshots match 2.2; G2 videos |
| 2 | expert walks the T-maze | **G1** |
| 3 | pilot of 50 episodes → full 3000 + 150 | **G3**, KB per frame |
| 4 | stage A, 64 px | **G4** |
| 5 | stage B, DINO 224 | **G4** + A vs B |
| 6 | System 2 T-maze test | learning curve + failure reasons |
| 7 | colour game with priors (5b) | commit trial, accuracy, right rule |

---

## Appendix A1: verified env subclass (rendering)

A1 shows the first verified version: a T-only map and a green food disc. Build the final env with **PMAP from 2.1**
(three arms), **white food**, and one sphere geom per arm per colour, named `ball_<arm>_<colour>`, radius 0.6,
1 m beyond the arm-end cell centre. All are alpha-toggled the same way. The three-arm render was verified the same day.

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
- the amber box cue (a second geom, toggled like the food);
- the `set_tasks()` override;
- per-episode `reset(cue, food_arm)`;
- the eating logic in `step()`.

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
