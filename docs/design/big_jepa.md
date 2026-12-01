# A complete large JEPA world model (design, 1 Dec 2026)

The foundation for everything else (RGM System 2, reflex, the animal). Goal: take the strongest released JEPA
encoder and give it every property the recent papers show a planning world model needs, so it is useful to us and
releasable for others. The user's rule: start from the released weights; if light adaptation (LoRA) is not enough,
replace components with the papers' versions and fine-tune the weights from their current values.

## The parts and where each comes from

| Part | What it is | Paper | Status |
|---|---|---|---|
| **Trunk** | V-JEPA 2.1 ViT-L/16 (300M), image mode, 224 px, frozen lower 16 blocks (cached tokens) | V-JEPA 2.1; La-JEPA (LoRA on last 8 blocks, grid pooling) | done (`system2/vjepa_encoder.py`, `vjepa_upper.py`) |
| **Map objective** | no stop-gradient prediction + variance floor + slow channels (last 1/8 of the latent) | Content–Geometry (Slow SVReg) | done (`system2/slow_svreg.py`); our spectral / topM floors fix the sliced floor's loophole at large D |
| **Predictor** | gated residual `ẑ' = z + c ⊙ f(z, a)`, c₀ = 0.1, block-causal over 3 frames | Content–Geometry eq. 3 | done |
| **Levels** | predictors at 1 / 4 / 16 model frames (5 / 20 / 80 env steps), each on its own latent | H-JEPA; PLAN_KITCHEN | to build after the encoder is chosen |
| **Fast adaptation** | one gradient step per replan on the predictor's first block + the encoder head, 5 most recent transitions, training learning rates | AdaJEPA (`predfirst+enclast`) | done for H-JEPA (`system2/reflex_ttt.py`); port to this model |
| **Persistent adaptation** | predictor-only updates kept across episodes, dense replay (a window at every offset), encoder frozen so places don't drift | JEPA-TTT | to build |
| **Planning-aware adaptation** | in goal mode add the planner's cost with optimism weight α_k ∝ √(k/K_max), anchored to observed transitions | OpTTA | to build |
| **Counterfactual moves** | `ẑ(a′) = z′ + μ(z,a′) − μ(z,a)` from one real outcome; valid because a squared-loss predictor on a frozen encoder identifies the conditional mean (Thm 3.7, Cor. 3.8). Needs action coverage in the data (exploration noise). Fails at contacts | Counterfactual WM | to build; gate by residual ‖z′ − μ(z,a)‖ |
| **Map checks** | held-out readouts (content), jaggedness J, cost-to-goal ρ, effective dimension | Content–Geometry Sec. 3 | done (`map_checks`) |

## How the trunk is adapted (in order; stop at the first that passes)

Pass = content ≈ frozen V-JEPA (arm 0.94, gripper 0.72, light 0.98, kettle quat 0.65), J clearly below frozen
V-JEPA's 5.7 (target ≈ 1–2), ρ ≥ frozen V-JEPA's 0.57. Same 160 held-out episodes for every run.

| Stage | Trunk | Trainable | Paper analogue | Run |
|---|---|---|---|---|
| S0 | all frozen | head + predictor (minutes) | two-stage: frozen SG trunk + SVReg head, head SVReg weight 1 (Cube: J 1.16, ρ 0.86) | `vjepa_frozen_svreg_l1`, `vjepa_frozen_slow_l1_b1` |
| S1 | lower 16 frozen | LoRA r16 α32 on blocks 16–23 + head + predictor | La-JEPA recipe + Slow SVReg | `vjepa_lora_spectral128_b1` (β = 1); earlier β = 1/30 failed (J 4.5, ρ 0.32) |
| S2 | lower 16 frozen | blocks 16–23 fully (`--lora-rank 0`, ~103M) from pretrained weights | Slow SVReg end to end, warm start | after S1 if needed; lower encoder lr (1e-5, the paper's two-stage trunk lr) |
| S3 | lower 8 frozen | blocks 8–23 | — | only if S2 improves geometry but not content |

Knobs the paper gives: floor weight λ (Cube 30 for full Slow SVReg, 1 for a two-stage head), slowness β (Table 6
says 1/λ, Fig. 5 runs β = 1 with λ = 10), gate c₀ = 0.1, encoder lr 1e-4 (Cube), predictor lr 5e-4, no schedule.

## Data rules

- The D4RL kitchen demos may train the encoder and predictor; the RGM's place map comes from the agent's own
  exploration (user rule, 27 Nov).
- Counterfactual moves need actions that cover what the planner queries: add exploration noise when collecting play.

## What "complete" means before building the agent on it

1. An encoder that passes the map checks above.
2. Predictors at three time scales, each passing J/ρ checks on its own latent.
3. Fast + persistent test-time adaptation, checked on a changed body or scene (prediction error and planning).
4. Counterfactual move error measured against real outcomes, with the contact gate.
5. One goal solved end to end with RGM + reflex on FrankaKitchen.

Release (weights, code, checks) is the user's decision once 1–4 hold.
