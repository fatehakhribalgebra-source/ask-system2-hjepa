# Rebuild everything the Kitchen V-JEPA LoRA run needs on a fresh Windows machine (all of it is git-ignored).
# Steps from docs/notes/2026-11-27_handoff.md ("What a restart loses") and docs/notes/2026-11-30_handoff.md ("Rebuild").
# Run detached:  Start-Process pwsh -ArgumentList '-File', '<this file>' -RedirectStandardOutput logs\rebuild.log ...
# Each step is skipped if its output already exists, so the script can be re-run after a failure.
$ErrorActionPreference = 'Continue'
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
$Conda = "$env:LOCALAPPDATA\miniconda3\Scripts\conda.exe"
$PY = "$env:LOCALAPPDATA\miniconda3\envs\hjepa\python.exe"
$env:HJEPA_HOME = "$Repo\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = '1'
$env:MINARI_DATASETS_PATH = "$Repo\data\minari"
function Step($m) { "== $m  $(Get-Date -Format T)" }

Step 'conda env'
if (-not (Test-Path $PY)) {
    & $Conda create -y -n hjepa --override-channels -c conda-forge python=3.11.13
}
"exit $LASTEXITCODE"

Step 'H-JEPA clone + patch'
if (-not (Test-Path "$Repo\H-JEPA\.git")) {
    git clone https://github.com/kevinghst/H-JEPA.git "$Repo\H-JEPA"
    git -C "$Repo\H-JEPA" checkout 97054ecaff83e13839195ec4b92d74c08a0127c5
    git -C "$Repo\H-JEPA" apply "$Repo\hjepa_changes\hjepa_modified_files.patch"
    "apply exit $LASTEXITCODE"
    Copy-Item -Recurse -Force "$Repo\hjepa_changes\new_files\h_jepa\*" "$Repo\H-JEPA\h_jepa\"
}

Step 'pip install H-JEPA (torch cu128)'
Set-Location "$Repo\H-JEPA"
& $PY -m pip install -e ".[train,env]" --extra-index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { 'retry (antlr4 wheel)'; & $PY -m pip install -e ".[train,env]" --extra-index-url https://download.pytorch.org/whl/cu128 }
"exit $LASTEXITCODE"
Set-Location $Repo
& $PY -m pip install imageio-ffmpeg huggingface_hub minari==0.6.0 gymnasium-robotics==1.4.2
"extras exit $LASTEXITCODE"
& $PY -c "import torch; print('TORCH', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

Step 'V-JEPA 2 code'
if (-not (Test-Path "$Repo\third_party\vjepa2\.git")) {
    git clone https://github.com/facebookresearch/vjepa2.git "$Repo\third_party\vjepa2"
    git -C "$Repo\third_party\vjepa2" checkout 204698b
    "exit $LASTEXITCODE"
}

Step 'Kitchen data (Minari D4RL/kitchen)'
& $PY experiments/kitchen/inspect_minari.py
"exit $LASTEXITCODE"

Step 'render frames256'
& $PY experiments/kitchen/render_dataset.py --workers 8
"exit $LASTEXITCODE"

Step 'training frames train224_k5'
if (-not (Test-Path "$Repo\data\kitchen\train224_k5\frames.npy")) {
    & $PY experiments/kitchen/build_frames.py --size 224 --k 5
    "exit $LASTEXITCODE"
}

Step 'wait for V-JEPA weights'
$W = "$Repo\data\vjepa2\vjepa2_1_vitl_dist_vitG_384.pt"
while (-not (Test-Path "$W.done")) { Start-Sleep 30 }

Step 'V-JEPA lower-16 token cache'
if (-not (Test-Path "$Repo\data\kitchen\train224_k5\vjepa21L_lower16.npy")) {
    & $PY experiments/kitchen/cache_vjepa_lower.py --k 16
    "exit $LASTEXITCODE"
}
Step 'REBUILD DONE'
