# Push-T: handoff, 16 Dec 2026

Branch `pusht-content-geometry-2026-12-16` (never main). **The lab PC powers off every evening around 21:32 (Sundays around 19:17) and is wiped**, so
everything has to be on this branch before that. `scripts/runs_2026-12-16/autopush.ps1` pushes on a timer; start it first.

## The experiment
Content ("what") = frozen DINOv2 ViT-S/14 patch tokens. Geometry ("where") = one 128-d token of a ResNet head trained on Push-T with Slow SVReg
(arXiv 2611.35007), then frozen. One decoder-only transformer takes the current and past (content, geometry, action) and predicts the next content and
geometry (squared error on both, equal weight). Never an input: the next state. Env and data as in DINO-WM, nothing added.
Question: does planning on geometry + content do better than on geometry only?

## Results (success out of 150 tasks, seeds 100 101 102, goal 25 env steps away)
| Planner's score | Success |
|---|---|
| geometry head alone with its own small predictor | 96.7 % |
| joint 7x7, geometry only | 96.7 % |
| joint 7x7, geometry + content (w = 1) | 96.7 % |
| joint 7x7, content only | 77.3 % (116 of 150) |
| paper, Slow SVReg (mean of six trained models) | 87.3 % |

Caveats: one trained model per row against the paper's six; the paper does not state its goal distance (25 is the lab code's default); near the ceiling,
so the standard test has little room to show a gain from content. First head (repo encoder): 36.7 %, replaced by the lab's encoder.

## Farther goals (50 env steps), state on 16 Dec 18:20
- Quick look, joint 7x7, the same 16 tasks: geometry only 9 of 16, geometry + content 11 of 16 (content fixed 3 tasks and lost 1). Far too few tasks to conclude.
- Geometry head alone, the real test: seed 100: 33 of 50; seed 101: 29 of 50; seed 102: 26 of 50.
- Still to run: `joint7_{geometry,both,content}_goal50`, 3 x 50 tasks each, roughly 40 min per 50 tasks.

## Left to do
1. Goals twice as far (50 steps; agreed with Fateh, reported apart from the standard test): `head_alone_goal50`, `joint7_{geometry,both,content}_goal50`.
   `preview_joint7_*_goal50` is only a quick look (first 16 tasks of seed 100, its own noise), not part of these results.
   `scripts/runs_2026-12-16/plan_joint.ps1 -Tag joint7` skips every finished batch of 50 tasks and goes on. About 20-30 min per batch at 25 steps, longer at 50.
2. 14x14 content tokens: a short safety run, then `python experiments/pusht/world_model.py --tag joint14 --grid 14 --width 512 --depth 8`
   (estimate 4-5 h, 8 GB GPU), then `plan_joint.ps1 -Tag joint14` (about 3x slower than 7x7, roughly 3 h or more per score). Training and all its planning may not
   fit into one day. The full training checkpoint is over GitHub's 100 MB limit, so an interrupted training starts again.
3. Report: training curves, the side-by-side table, update `results/pusht/diagram.html` and its artifact (slug c5088f32-9f4a-4c24-804a-a88fb1f59376).

One GPU job at a time. The scripts stop with an error at 75 % of GPU memory.

## Files
| What | Where |
|---|---|
| Geometry head, frozen | `checkpoints/pusht/geo_lab128_fp16.pt` |
| Joint model 7x7, 50k steps | `checkpoints/pusht/joint7_fp16.pt` |
| First head, kept for the record | `checkpoints/pusht/geo_resnet128_fp16.pt` |
| Training curves | `results/pusht/geometry/*.json`, `results/pusht/joint/*.json` |
| Planning, written after every 50 tasks | `results/pusht/planning/*.json` |

Lost with the PC: the full checkpoints with optimizer state, only needed to continue training. The fp16 copies are enough for planning.

## Setup on a fresh PC
Layout: `pusht/repo` (this repo), `pusht/.venv`, `pusht/data`.
1. Python 3.12 venv in `pusht/.venv`; `pip install -r scripts/runs_2026-12-16/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128`.
   Import torch before cv2 / decord, or its DLLs fail to load.
2. In `repo/third_party`: `agentic-learning-ai-lab/temporal-straightening` at 2c3c7666a69a730042590d548c6731259c4183ac and
   `facebookresearch/dinov2` at 7764ea0f912e53c92e82eb78a2a1631e92725fc8.
3. Data, 2.6 GB: https://huggingface.co/datasets/gaoyuezhou/dino_wm/resolve/main/datasets/pusht_noise.zip (OSF was too slow). Unpack to `pusht/data/pusht_noise/{train,val}`.
4. `python experiments/pusht/data.py` builds the cache (3 GB), `python experiments/pusht/check_env.py` checks the env.
This list was written from the working setup; it has not been replayed on a clean PC.
