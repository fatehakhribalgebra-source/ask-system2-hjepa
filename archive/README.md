# Archive

Kept in case something here is needed again. Nothing in the live code imports from this folder.

## `proposal_v0_free_lunch/` (18–19 Nov 2026)

The first design ([docs/design/v0_proposal_free_lunch.md](../docs/design/v0_proposal_free_lunch.md)): a pattern source
(fractal, Lorenz, noise…) drives a reservoir that proposes latent goals for H-JEPA, scored by an EFE-like objective.
Also the first active-inference agents that treated H-JEPA level 3 as their environment. The line was paused on
19 Nov: no condition separated from its shuffled control. The results are still in
[results/free_lunch_exploration/](../results/free_lunch_exploration/) and the report in
[docs/reports/](../docs/reports/).

| Folder | What |
|---|---|
| `system2/` | Goal engines v1/v2/v3, CEM, EFE, generator; macro-action VAE; latent dynamics; level-3-as-environment; discrete and deep active inference; goal bank |
| `experiments/` | Exploration runners for AntMaze, FourRoom, Crafter and the Free Lunch maze; their run scripts; the summary, contrast and report builders |
| `envs/` | Craftax-Classic wrapper, Crafter action embedding, Free Lunch grid maze |
| `checkpoints/` | Crafter-fine-tuned H-JEPA (87 MB) and the macro-action VAE |

These files are frozen as they were. They import each other as `system2.<module>` and `envs.<module>`, so to run one,
move the files it needs back to the repo root (`git mv`) first.

## `results/`

| Folder | Why it is here |
|---|---|
| `crafter_INVALID_autoreset/` | A Crafter run its author marked invalid (environment auto-reset). The kept Crafter run is `results/free_lunch_exploration/crafter/` |
| `smoke_restore_2026-11-27/` | One smoke test after a restore |
