# Results index

One folder per question. Each row points to the session note that explains the run. Per-task results are JSON files
(`success`, `steps_to_success`, planner stats). Unless stated otherwise: Visual AntMaze medium, 350-step budget, H-JEPA
level 3 every 20 env steps.

New runs of `experiments/antmaze/eval_l3_planner.py` land in `results/antmaze/runs/` unless `--out` says otherwise.

## `antmaze/reproduction/`: does the paper's H-JEPA work here? (18–19 Nov)

| Folder | What | Result | Note |
|---|---|---|---|
| `hjepa_paper_eval_seed42/` | Paper 3-level H-JEPA eval after the Windows black-frame fix | 9/13 (69 %) vs paper 73.3 ± 3.5 | [19 Nov](../docs/notes/2026-11-19.md) |
| `goal_as_latent/` | Goal given only as its level-3 latent | 7/8 | 19 Nov |
| `diag/`, `render_parity.png` | Single-task diagnostics; our renders next to the authors' stored eval pixels | led to the black-frame fix (one `World` per process) | 18–19 Nov |

## `antmaze/level3_planners/`: what can replace H-JEPA's level-3 planner? (19–20 Nov)

| Folder | What | Result | Note |
|---|---|---|---|
| `aif_planners_19nov/` | Tschantz and Fountas active-inference agents as level-3 planner | Tschantz 15-step 8/13, gd 9/13 | [19 Nov](../docs/notes/2026-11-19.md) |
| `rgm_variants_20nov/` | Every RGM variant on tasks 0–12; `summary_A.md` has all tables; `replays/` | paper-style RGM 13/13, 13/13, 11/13 | [20 Nov](../docs/notes/2026-11-20.md) |

## `antmaze/val_split_map/`: RGM whose map was counted from the **validation split**

Built from 1,250 episodes of `visual_antmaze_medium_stitch_val.h5`. The eval tasks come from a separate file
(`expert_grid_d3_n50.pt`), so this is not test leakage, but System 2 saw data that neither H-JEPA's training nor its
own planner used. Since 27 Nov maps must come from the agent's own play; these results are to be replaced by a
train-split or play-built map.

| Folder | What | Result | Note |
|---|---|---|---|
| `paper_protocol_76pct/` | 50 tasks × seeds 42/43/44, unseeded start poses | **76.0 ± 4.2 %** (vs paper gd 73.3 ± 3.5) | [20 Nov](../docs/notes/2026-11-20.md) |
| `e0_repro_82pct/` | Tasks 0–12, seed 42, 3 seeded start poses, RGM vs gd paired; `summary.md` | **RGM 82.1 ± 2.6 %**, gd 56.4 ± 5.1 %; RGM 46 steps faster (median, p = 0.041) | [27 Nov](../docs/notes/2026-11-27.md) |
| `e0_probe/` | Finding the noise source (start-pose settling) | same seed + pose reproduces step for step | 27 Nov |
| `ttt_smoke/` and `e0_repro_82pct/rgm_paper_ttt/` | Reflex test-time adaptation (AdaJEPA-style) | 76.9 ± 4.4 % (no change beyond noise); prediction error −10 % L1, −16 % L2 | 27 Nov |
| `paper_protocol_partial_23nov/` | Partial reruns on a new machine: base, obs10, agent, agentp | no significant difference | [23 Nov](../docs/notes/2026-11-23.md) |
| `rerun_seed42_24nov/` | Offline map rerun on the 24 Nov machine | 11/13 | [24 Nov](../docs/notes/2026-11-24.md) |
| `screens/` | rgm_screen, rgm_full_screen, rgm_speed, rgm_agent_smoke, risk_planner_s42 | risk planner 8 → 11/13 | 23–25 Nov |

## `antmaze/play_map/`: maps the agent built by playing (24–26 Nov)

| Folder | What | Result | Note |
|---|---|---|---|
| `curious/seed*/` | Explore-then-goal runs (CuriousRGM, CalibRGM); `dump_*` holds the per-step z3 streams | curious 9/13, random 8/13 after 25 explore episodes | [24 Nov](../docs/notes/2026-11-24.md) |
| `stream_k64/` | K=64 PaperRGM fitted on play streams, old planner | curious B50 13/13 on 24 Nov, but 7/13 when re-run 26 Nov | 24 and 26 Nov |
| `paper_protocol_play_map/` | Curious play map, 50 tasks × 3 seeds | 51.3 ± 4.4 % (different machine from the 76 %, so not comparable) | [26 Nov](../docs/notes/2026-11-26.md) |
| `risk_planner_s42/`, `risk_planner_imagined_s42/` | Risk planner on the play map, without and with F3-imagined counts | 11/13 without, 4/13 with imagined counts | 25–26 Nov |
| `live_rgm_smoke/` | LiveRGM: no offline map, states grown while playing | 3/6, many failed hops | 23 Nov |

## `antmaze/life/`: one continuous life, no resets (26 Nov)

| Folder | What | Result | Note |
|---|---|---|---|
| `life_v1/seed42/` | 7,000 play steps, then 20 goals | 3/20; play stays near home; stuck from step ~9,800 | [26 Nov](../docs/notes/2026-11-26.md) |
| `life_v2_smoke/` | Life with sleep refits (smoke only; full runs were killed before saving) | – | 26 Nov |

## `antmaze/geometry/`

`release_s{42,43,44}.json`: how good z3 is as a map (probe R² 0.997, jaggedness 2.2 vs 1.5, local Spearman 0.82).
[26 Nov](../docs/notes/2026-11-26.md).

## `kitchen/`: FrankaKitchen with V-JEPA 2.1 and Slow SVReg (27 Nov →)

Map checks of encoders (content readouts, jaggedness J, cost-to-goal ρ). Tables in
`compare_maps_partial/summary.md` and `slow_svreg/<run>/metrics.jsonl`. See
[30 Nov handoff](../docs/notes/2026-11-30_handoff.md). Checkpoints (`ckpt.pt`) are git-ignored.

## `free_lunch_exploration/`: the first design (18–19 Nov)

Pattern-driven exploration in AntMaze, FourRoom and Crafter, against shuffled-pattern, noise and random controls.
`summary_{antmaze,fourroom,crafter}.md` hold the ANOVA / Tukey tables. No pattern separated from its shuffled control.
Code is in `archive/proposal_v0_free_lunch/`.
