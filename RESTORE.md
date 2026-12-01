# ASK: System 2 over H-JEPA — how to restore this project

Everything that cannot be re-downloaded is in this repository. The ~41 GB of data and the H-JEPA clone are
left out on purpose; the steps below rebuild them.

## What is here
The layout is described in [README.md](README.md#layout); results are indexed in
[results/README.md](results/README.md); trained models and the data they were built from in
[checkpoints/README.md](checkpoints/README.md). The 18-19 Nov exploration code is in `archive/` (see
[archive/README.md](archive/README.md)): its re-run commands below need those files moved back first.

## Restore on a new Windows machine
Verified on 20 Nov 2026 (RTX 5070 Ti, Windows 11, about 1 h end to end).
```bash
winget install --id Git.Git -e --source winget
winget install --id GitHub.cli -e --source winget
winget install --id Anaconda.Miniconda3 -e --source winget     # installs to %LOCALAPPDATA%\miniconda3
git config --global core.longpaths true                         # needed for deep paths on Windows
gh auth login                                                   # interactive, in your own terminal
gh repo clone fatehakhribalgebra-source/ask-system2-hjepa C:\Users\<you>\Documents\ask-system2-hjepa
cd C:\Users\<you>\Documents\ask-system2-hjepa
git clone https://github.com/kevinghst/H-JEPA.git
cd H-JEPA && git checkout 97054ecaff83e13839195ec4b92d74c08a0127c5
git apply ../hjepa_changes/hjepa_modified_files.patch
xcopy /E /I /Y ..\hjepa_changes\new_files\h_jepa h_jepa
# conda-forge only (avoids accepting Anaconda's default-channel terms of service)
%LOCALAPPDATA%\miniconda3\Scripts\conda.exe create -y -n hjepa --override-channels -c conda-forge python=3.11.13
set PY=%LOCALAPPDATA%\miniconda3\envs\hjepa\python.exe
%PY% -m pip install -e ".[train,env]" --extra-index-url https://download.pytorch.org/whl/cu128
# if this fails on antlr4-python3-runtime, just run the same command again (transient wheel-build failure)
%PY% -m pip install craftax imageio-ffmpeg huggingface_hub
cd ..
%PY% -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect 2.7.1+cu128 True
```
Use `%PY%` (the env's python.exe) for every command below; `hf` is `%LOCALAPPDATA%\miniconda3\envs\hjepa\Scripts\hf.exe`.
Environment variables for every session (PowerShell):
```bash
$env:HJEPA_HOME="$PWD\data"; $env:HOME=$env:USERPROFILE; $env:PYTHONUTF8="1"
```

## Rebuild the data
```bash
hf download jepa-world-models/h-jepa --local-dir data/ckpts --include "fourroom/fourroom_hjepa_l3/*" --include "ant/ant_hjepa_l3/seed42/*"
hf download jepa-world-models/h-jepa --repo-type dataset --local-dir H-JEPA/h_jepa/assets --include "eval_trajs/*"
hf download jepa-world-models/h-jepa --repo-type dataset --local-dir data/datasets --include "visual_antmaze_medium_stitch_val.h5"
mkdir data\ckpts\crafter\crafter_ft_hjepa_l3\seed42
copy archive\proposal_v0_free_lunch\checkpoints\crafter_ft_hjepa_l3\* data\ckpts\crafter\crafter_ft_hjepa_l3\seed42\
copy checkpoints\system2\*.pt data\
python experiments/antmaze/build/build_macro_action_data.py      # data/macro_actions_ant_l3_h5.npz (real level-3 transitions)
python experiments/antmaze/build/build_z3_game_assets.py         # data/z3_game_assets.pt (macro-action prototypes, eval-only xy probe)
```
RGM data (20 Nov 2026 work). The paper-style RGM models are committed in `checkpoints/rgm/`; copy them to `data/`.
The AntMaze seeds 43/44 checkpoints and the latent sequences are needed to rebuild or extend them:
```bash
hf download jepa-world-models/h-jepa --local-dir data/ckpts --include "ant/ant_hjepa_l3/seed43/*" --include "ant/ant_hjepa_l3/seed44/*"
copy checkpoints\rgm\*.pkl data\
copy data\rgm_paper_z3_k64_seed42.pkl data\rgm_paper_z3_k64.pkl
python experiments/antmaze/build/build_latent_seqs.py                                    # seed 42 -> data/latent_seqs_ant_l2_l3.npz
python experiments/antmaze/build/build_latent_seqs.py --ckpt data/ckpts/ant/ant_hjepa_l3/seed43/ant_hjepa_l3_object.ckpt --out data/latent_seqs_ant_l2_l3_seed43.npz
python experiments/antmaze/build/build_latent_seqs.py --ckpt data/ckpts/ant/ant_hjepa_l3/seed44/ant_hjepa_l3_object.ckpt --out data/latent_seqs_ant_l2_l3_seed44.npz
python experiments/antmaze/build/build_rgm_paper.py --level 3 --k 64 --seqs data/latent_seqs_ant_l2_l3_seed43.npz --out data/rgm_paper_z3_k64_seed43.pkl   # rebuild only if needed
python experiments/antmaze/build/build_rgm_l3.py --k 64                                  # action-planner RGM (103 MB, not committed)
```
Fair AntMaze comparison (queued 1 Dec 2026, not yet run). RGM with a map counted from the **train split** vs
H-JEPA's own planner (gd), paired: 50 tasks x seeds 42/43/44 x 3 seeded start poses, 18 jobs, ~9 h on a free GPU.
The three maps are committed in `checkpoints/rgm/`, so the 22 GB train split is NOT needed to run the eval.
```bash
hf download jepa-world-models/h-jepa --local-dir data/ckpts --include "ant/ant_hjepa_l3/seed42/*" --include "ant/ant_hjepa_l3/seed43/*" --include "ant/ant_hjepa_l3/seed44/*"
hf download jepa-world-models/h-jepa --repo-type dataset --local-dir H-JEPA/h_jepa/assets --include "eval_trajs/*"
hf download jepa-world-models/h-jepa --repo-type dataset --local-dir data/datasets --include "visual_antmaze_medium_stitch_val.h5"
copy checkpointsgmgm_paper_z3_k64_train_seed*.pkl data%PY% experiments/run_queue.py scripts/runs_2026-12-01/queue_fair_antmaze.py --parallel 3     # restartable; results in results/antmaze/train_split_map/paired_50x3/
```
Only to rebuild the maps: `hf download ... --include "visual_antmaze_medium_explore_stitch_train.h5"` (21,977,637,109
bytes), then `bash scripts/runs_2026-12-01/build_train_split_maps.sh` (~4 min per seed).

Push-T (next session; code ready, nothing built yet). Checkpoints and val split from the H-JEPA release; the TRAIN
split is LeWM's release (13.1 GB compressed, MIT). Build the RGM from TRAIN only: the eval tasks come from val.
```bash
hf download jepa-world-models/h-jepa --local-dir data/ckpts --include "pusht/pusht_hjepa_l2/*" --include "pusht/pusht_hjepa_l3/*"
hf download jepa-world-models/h-jepa --repo-type dataset --local-dir data/datasets --include "pusht_expert_val.h5"
hf download jepa-world-models/h-jepa --repo-type dataset --local-dir H-JEPA/h_jepa/assets --include "eval_trajs/pusht/*"
hf download quentinll/lewm-pusht --repo-type dataset --local-dir data/datasets --include "*.zst"
%PY% -c "import zstandard as z; z.ZstdDecompressor().copy_stream(open('data/datasets/pusht_expert_train.h5.zst','rb'), open('data/datasets/pusht_expert_train.h5','wb'))"
%PY% experiments/antmaze/build/build_latent_seqs.py --env pusht --data data/datasets/pusht_expert_train.h5 --ckpt data/ckpts/pusht/pusht_hjepa_l2/seed42/pusht_hjepa_l2_object.ckpt --episodes 3000 --out data/latent_seqs_pusht_l2_seed42.npz
%PY% experiments/antmaze/build/build_rgm_paper.py --level 2 --k 64 --seqs data/latent_seqs_pusht_l2_seed42.npz --out data/rgm_paper_pusht_z2_seed42.pkl
%PY% experiments/antmaze/eval_l3_planner.py --env pusht --levels 2 --planner rgm_paper --rgm-obs-level 2 --rgm-paper-path data/rgm_paper_pusht_z2_seed42.pkl --seed 42 --tasks 0 1 2 --out results/pusht_smoke
```
(For the 3-level Push-T model use `--level 3 --n-levels 2`: Push-T episodes give only ~5 z3 steps.)

Third-party active-inference code (cloned, not committed):
```bash
git clone https://github.com/alec-tschantz/rl-inference third_party/rl-inference
git -C third_party/rl-inference checkout 007dba5836b79417aaa0aa6216492745aa9e1bb3
git clone https://github.com/zfountas/deep-active-inference-mc third_party/deep-active-inference-mc
git -C third_party/deep-active-inference-mc checkout d7e76d828635a7687c1ab446645db4d9bb12584e
```
Windows note: MuJoCo renders through glfw, and every `World` created after the first in a process renders black
frames. Run one `World` per Python process (the AntMaze eval does this via `experiments/antmaze/run_ant_eval_isolated.py`).
CrafterPlay (only needed to retrain the Crafter model): download shards from Harvard Dataverse
(survival `doi:10.7910/DVN/FHR2KS`, gatherer `doi:10.7910/DVN/JXNHRB`; we used parts 0000–0001 of each),
extract with `tar -xf <shard>.tar.zst -C data/crafter/raw --exclude "*.pkl"`, then
`python -I archive/proposal_v0_free_lunch/experiments/build_crafter_h5.py --per-source 40 --size 144 --name crafter_play144_train`.

## Re-run
The first four lines are the archived 18-19 Nov runs (move their files back from `archive/` to run them).
```bash
python archive/proposal_v0_free_lunch/experiments/fourroom_explore.py --goal-source pattern:fractal --episodes 3 --steps 600 --fast --record
python archive/proposal_v0_free_lunch/experiments/fourroom_explore_v2.py --goal-source v2:fractal --episodes 3 --steps 600 --record
python archive/proposal_v0_free_lunch/experiments/crafter_explore.py --goal-source pattern:fractal --episodes 5 --steps 1000 --record
python archive/proposal_v0_free_lunch/experiments/contrasts.py; python archive/proposal_v0_free_lunch/experiments/build_report.py
python experiments/antmaze/run_ant_eval_isolated.py                                   # paper AntMaze eval (9/13 on tasks 0-12)
python experiments/antmaze/eval_l3_planner.py --planner tschantz --plan-len 15 --tasks 0 1 2 3 4 5 6 7 8 9 10 11 12
# paper-style RGM, paper protocol (50 tasks, one seed per run; run seeds 42/43/44 in parallel, ~1.5 h each)
python experiments/antmaze/eval_l3_planner.py --planner rgm_paper --rgm-obs-level 3 --seed 42 --rgm-paper-path data/rgm_paper_z3_k64_seed42.pkl --tasks 0 1 ... 49 --out results/antmaze/val_split_map/paper_protocol_76pct/seed42
python experiments/antmaze/eval_l3_planner.py --planner rgm --rgm-mode bridge --rgm-learn --rgm-lr 10 --tasks 0 ... 12   # best action-planner RGM
python experiments/antmaze/record_l3_planner.py --planners rgm_paper_z3 --tasks 3 10 --out results/antmaze/val_split_map/paper_protocol_76pct/replays
```
