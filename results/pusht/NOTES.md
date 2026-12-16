# Push-T run, 16 Dec 2026: where things are

Branch `pusht-content-geometry-2026-12-16`, saved automatically every 30 minutes by `scripts/runs_2026-12-16/autopush.ps1`.

| What | Where | State |
|---|---|---|
| Geometry head (lab encoder, 128-d, frozen) | `checkpoints/pusht/geo_lab128_fp16.pt` | done |
| First head (repo encoder, plans badly, kept for the record) | `checkpoints/pusht/geo_resnet128_fp16.pt` | done |
| Joint model, 7x7 content tokens | `checkpoints/pusht/joint7_fp16.pt` | done, 50k steps |
| Training curves | `results/pusht/geometry/*.json`, `results/pusht/joint/*.json` | |
| Planning results, written after every 50 tasks | `results/pusht/planning/*.json` | 7x7 comparison running |
| Logs | `results/pusht/logs/` | |

Only on the lab PC: the full checkpoints with optimizer state (`checkpoints/pusht/geo_lab128.pt`, `geo_resnet128.pt`, `joint7.pt`; the last
is 456 MB, over GitHub's 100 MB limit). They are only needed to continue training. The fp16 copies above are enough for planning.

To redo the 7x7 planning comparison: `scripts/runs_2026-12-16/plan_joint.ps1 -Tag joint7` (starts all its tests from the beginning).
Next: the 14x14 model, `python experiments/pusht/world_model.py --tag joint14 --grid 14 --width 512 --depth 8`.
