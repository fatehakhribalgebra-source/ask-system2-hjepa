# Machine B — restart plan (2 Dec 2026, after the freeze)

Paste this into the new Claude chat on machine B as its first message, together with
"read `docs/notes/2026-12-01_handoff.md`, section *Machine B*, on branch `math-approach`".

## What happened

Machine B froze while training the ~40M DINO-WM-based world model (no keyboard response, fans at full speed)
and had to be powered off. It is a uni machine, so the restart wiped it. Nothing from 2 Dec was pushed:
**today's machine B chat, its code changes and its results are gone.** Everything up to the 1 Dec handoff
is safe on GitHub (`ask-system2-hjepa`, branch `math-approach`).

Most likely cause: RAM ran out, not the GPU (a ~40M model is small for a 16 GB RTX 5070 Ti). On Windows each
data-loader worker is a full copy of the Python process, and DINO-WM-style datasets can be loaded into RAM.

## Rules for today (new, because of the freeze)

1. **Push every 15–20 minutes.** Code, logs, metrics and small checkpoints go to a branch
   `machine-b-2026-12-02` (see the auto-push script below). A freeze or a reset must cost minutes, not the day.
2. **Safe training settings from the first run:** data-loader workers = 2 (`num_workers` in the config/CLI),
   a smaller batch size than the default to start, and do not preload the whole dataset into RAM if the code
   has an option for that.
3. **Watch memory for the first 5 minutes of every run** (Task Manager → Performance). If RAM goes above ~85 %,
   stop the run and lower workers / batch size before continuing.
4. **Set the training process to *Below normal* priority** (Task Manager → Details → right-click → Set priority),
   so the desktop stays responsive and the job can be stopped.
5. Before downloading the released checkpoints from Google Drive: **check the sizes and tell Fateh first** (user rule).

## Steps, in order

### 0. Restore (≈ 1 h)
- Portable Git / `gh` if the machine has none, `gh auth login`, `git config --global core.longpaths true`.
- `gh repo clone ask-system2-hjepa -- -c core.longpaths=true -b math-approach`, then `git switch -c machine-b-2026-12-02`.
- Environment: follow `RESTORE.md` (conda env `hjepa`, torch 2.7.1+cu128). Set `HJEPA_HOME=<repo>\data`,
  `HOME=%USERPROFILE%`, `PYTHONUTF8=1`.
- Start the auto-push script (below) **before** any training.

### 1. Ready-to-use 40M model: reproduce one number
- Code: `agentic-learning-ai-lab/temporal-straightening` (training, straightening loss) and
  `agentic-learning-ai-lab/adajepa` (test-time adaptation in MPC, CEM/GD planners). DINOv2 ViT-S/14 encoder
  (~21M) + ViT predictor depth 6 (~14M).
- Prefer their **released checkpoint** over training from scratch (sizes to Fateh first). Training is what froze
  the machine; evaluating a checkpoint needs far less memory.
- Their setup is Linux + MuJoCo 210. On Windows use PointMaze if it runs, or the maze envs we already run.
- Done when: one of their planning numbers is reproduced (or a clear note of why not), pushed.

### 2. Put System 2 on top: the new design (math approach, section 14)
`docs/design/math_approach.html`, section 14, **Place-Graph System 2 (v2), 1 Dec**. Nothing of it has been run yet.
It upgrades v1 (`system2/rgm_paper.py`, the 76 % planner) and reuses pieces in `rgm_risk.py`, `rgm_curious.py`,
`rgm_agent.py`. Changes A–F:
- **A** Dijkstra on edge cost −log P̂(j|i) − log E[ρ_ij] + λτ_i instead of BFS with the 1/16 cut and depth 16.
- **B** Collapse repeated states into one visit with a dwell time τ (semi-Markov).
- **C** Places = fine k-means K₀ = 256, merged by Bayesian model reduction on transition rows → K*.
- **D** Per-edge reflex success ρ_ij ~ Beta, updated only by real execution; data / lived / dreamt counts kept apart.
- **E** Novelty W_ij from the Dirichlet counts + ambiguity, so the agent explores with no goal.
- **F** Hold the plan while posterior mass on the plan window > θ, not for a fixed 4 steps.
- Plus regions (communities of the place graph) for a two-level route: region → exit place → place route.

Build it on the 40M model's latent, in the ablation order from the design:
**v1 → +B → +A → +C → +D → +regions → +F**, each kept only if it improves dev. Dev tasks first; test once,
on the frozen design. Maps come from the agent's own play (or the train split as a stopgap), never the val split.

### 3. Make it hierarchical
A slow level over the 40M model's latent. From the 1 Dec two-level check: **SVReg on the fast level,
Slow SVReg on the slow level** (together they keep the content of both). Give the slow level its own predictor
with a longer step (4–16 frames) and plan subgoals on it with the RGM; the fast level reaches them.

## Auto-push script (start before training)

Save as `scripts/runs_2026-12-02/autopush.ps1` and start it in its own terminal:

```powershell
param([int]$Minutes = 15)
while ($true) {
    git add -A logs results scripts system2 experiments docs 2>$null
    git commit -q -m "machine B autosave $(Get-Date -Format 'yyyy-MM-dd HH:mm')" 2>$null
    git push -q -u origin machine-b-2026-12-02 2>$null
    Start-Sleep -Seconds ($Minutes * 60)
}
```

Keep checkpoints over ~50 MB out of git (`.gitignore`); write the run's log and metrics to `logs/` / `results/`
so they are pushed.

## Gaps — fill in before starting

Today's machine B chat is lost, so anything decided there is not in this plan. Write down here what you remember
(which environment, which settings, anything about "the new design" that differs from section 14):

-
