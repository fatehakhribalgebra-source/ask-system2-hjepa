# Copied from scripts/restore_windows.ps1 @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
# One-command restore for a wiped Windows machine (written 3 Dec 2026). Safe to re-run: finished steps are skipped.
#
# Before it (interactive, once):
#   winget install --id Git.Git -e --source winget ; winget install --id GitHub.cli -e --source winget
#   gh auth login          (then open a new terminal)
#   gh repo clone fatehakhribalgebra-source/ask-system2-hjepa C:\hjepa ; cd C:\hjepa ; git switch <work branch>
# Then:
#   pwsh -File C:\hjepa\scripts\restore_windows.ps1
#
# Downloads: Miniforge, torch cu128 (3.05 GB) + packages, lab checkpoint (528.6 MB), maze states (13.3 MB),
# DINOv2 ViT-S/14 via torch.hub on first use. Restores the PointMaze (temporal-straightening) work, and Kitchen as of
# 3 Dec with -Kitchen; AntMaze and the older V-JEPA kitchen data are in RESTORE.md and the 27/30 Nov handoffs.
# Kitchen too: add -Kitchen (simulator 25 MB + pettingzoo 1 MB, demonstrations 151 MB, then about 8 min of rendering and encoding, 4 GB).
param([string]$Repo = 'C:\hjepa', [switch]$SkipEncode, [switch]$Kitchen)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$PSNativeCommandUseErrorActionPreference = $false
$env:Path = "C:\Program Files\Git\cmd;$env:USERPROFILE\Tools\Git\cmd;$env:Path"
$mf = "$env:USERPROFILE\Tools\miniforge3"      # not %LOCALAPPDATA%: the Claude app redirects writes there
$py = "$mf\envs\hjepa\python.exe"
$dl = "$Repo\data\downloads"
New-Item -ItemType Directory -Force $dl, "$env:USERPROFILE\Tools" | Out-Null

function Write-Step($m) { "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m }
function Assert-Exit($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }

# ---------------------------------------------------------------- 1. Miniforge (pinned, sha256 checked)
if (-not (Test-Path "$mf\Scripts\conda.exe")) {
    Write-Step 'Miniforge'
    $name = 'Miniforge3-26.9.4-0-Windows-x86_64.exe'
    $base = 'https://github.com/conda-forge/miniforge/releases/download/26.9.4-0'   # direct link: no API rate limit
    Invoke-WebRequest "$base/$name" -OutFile "$dl\$name"
    $want = '43638698F5EE811DEBAE27B0DC3AB5C0300129BD400A847376C4BD2F6BE15CEB'
    if ((Get-FileHash "$dl\$name" -Algorithm SHA256).Hash -ne $want) { throw 'Miniforge sha256 mismatch' }
    Start-Process "$dl\$name" -ArgumentList "/S /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /D=$mf" -Wait
}

# ---------------------------------------------------------------- 2. conda env
if (-not (Test-Path $py)) {
    Write-Step 'conda env hjepa'
    # conda-launchers is listed explicitly: the installer records it in base without its file list, and conda 26.9.4
    # then fails with "Could not find 'share/conda-launchers/cli-64.exe'" (3 Dec)
    & "$mf\Scripts\conda.exe" create -y -q -n hjepa --override-channels -c conda-forge python=3.11.13 conda-launchers
    Assert-Exit 'conda create'
}

# ---------------------------------------------------------------- 3. third-party code + our patches
if (-not (Test-Path "$Repo\H-JEPA")) {
    Write-Step 'H-JEPA code'
    git clone -q https://github.com/kevinghst/H-JEPA.git "$Repo\H-JEPA"; Assert-Exit 'clone H-JEPA'
    git -C "$Repo\H-JEPA" checkout -q 97054ecaff83e13839195ec4b92d74c08a0127c5; Assert-Exit 'checkout H-JEPA'
    git -C "$Repo\H-JEPA" apply "$Repo\hjepa_changes\hjepa_modified_files.patch"; Assert-Exit 'patch H-JEPA'
    Copy-Item -Recurse -Force "$Repo\hjepa_changes\new_files\h_jepa\*" "$Repo\H-JEPA\h_jepa\"
}
$ts = "$Repo\third_party\temporal-straightening"
if (-not (Test-Path $ts)) {
    Write-Step 'temporal-straightening code'
    git clone -q https://github.com/agentic-learning-ai-lab/temporal-straightening $ts; Assert-Exit 'clone TS'
    git -C $ts checkout -q 2c3c766; Assert-Exit 'checkout TS'
    git -C $ts apply "$Repo\scripts\runs_2026-12-02\patches\temporal-straightening_2c3c766.patch"; Assert-Exit 'patch TS'
}

# ---------------------------------------------------------------- 4. Python packages
& $py -c "import torch, hydra, gym, accelerate, mujoco, gdown, imageio_ffmpeg" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Step 'Python packages (torch is 3.05 GB)'
    $cu = 'https://download.pytorch.org/whl/cu128'
    Push-Location "$Repo\H-JEPA"
    & $py -m pip install --progress-bar off -e '.[train,env]' --extra-index-url $cu
    if ($LASTEXITCODE -ne 0) {
        # 2 Dec: "Permission denied" creating joblib's test/data/*.pkl.xz. Those are only joblib's own test files:
        # install joblib from a wheel without them, then run the install again.
        Write-Step 'install failed; retrying with joblib minus its test data'
        $jl = "$dl\joblib"; New-Item -ItemType Directory -Force "$jl\out" | Out-Null
        & $py -m pip download --no-deps -d $jl joblib; Assert-Exit 'download joblib'
        @'
import glob, os, sys, zipfile
d = sys.argv[1]
src = sorted(glob.glob(os.path.join(d, "joblib-*.whl")))[-1]
dst = os.path.join(d, "out", os.path.basename(src))
skip = "joblib/test/data/"
with zipfile.ZipFile(src) as a, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as b:
    for n in a.namelist():
        if n.startswith(skip):
            continue
        x = a.read(n)
        if n.endswith(".dist-info/RECORD"):
            x = b"".join(l for l in x.splitlines(True) if not l.startswith(skip.encode()))
        b.writestr(n, x)
print(dst)
'@ | Set-Content "$dl\repack_joblib.py"
        $whl = & $py -I "$dl\repack_joblib.py" $jl; Assert-Exit 'repack joblib'
        & $py -m pip install $whl; Assert-Exit 'install joblib'
        & $py -m pip install --progress-bar off -e '.[train,env]' --extra-index-url $cu; Assert-Exit 'pip install H-JEPA'
    }
    Pop-Location
    & $py -m pip install --progress-bar off gym==0.23.1 accelerate imageio-ffmpeg; Assert-Exit 'pip install extras'
}
& $py -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.cuda.get_device_name(0))"
Assert-Exit 'torch CUDA check'

# ---------------------------------------------------------------- 5. lab checkpoint + maze states (Google Drive)
$ck = "$Repo\data\ts_ckpts\medium_cos1e-1_projglobal_dim384_hw1_sgTrue_lr1e-6"
if (-not (Test-Path "$ck\checkpoints\model_latest.pth")) {
    Write-Step 'lab checkpoint (528.6 MB)'
    New-Item -ItemType Directory -Force (Split-Path $ck) | Out-Null
    & $py -m gdown --folder 'https://drive.google.com/drive/folders/16xu6O9TISuhZJFxbOfH0OEFV9Twb_eFh' -O $ck
    Assert-Exit 'checkpoint download'
    if (-not (Test-Path "$ck\checkpoints\model_latest.pth")) { throw "model_latest.pth not where expected under $ck" }
}
$st = "$Repo\data\ts_data\point_maze_medium_states"
if (-not (Test-Path "$st\states.pth")) {
    Write-Step 'maze states (13.3 MB)'
    & $py -m gdown 'https://drive.google.com/uc?id=1GjOsWUnCSa84ybti17aruMoUFR7DA_tG' -O "$dl\states.zip"
    Assert-Exit 'states download'
    Expand-Archive "$dl\states.zip" "$dl\states" -Force
    $f = Get-ChildItem "$dl\states" -Recurse -Filter states.pth | Select-Object -First 1
    if (-not $f) { throw 'states.pth not in the zip' }
    New-Item -ItemType Directory -Force $st | Out-Null
    Copy-Item -Recurse -Force "$($f.DirectoryName)\*" $st
}

# ---------------------------------------------------------------- 6. train-split latents (~3 min on the GPU)
if (-not $SkipEncode -and -not (Test-Path "$Repo\data\ts_latents\medium_train_meta.json")) {
    Write-Step 'encode train split'
    $env:HJEPA_HOME = "$Repo\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = '1'
    Push-Location $Repo
    & $py experiments/pointmaze_ts/encode_split.py --split train; Assert-Exit 'encode train split'
    Pop-Location
}

# ---------------------------------------------------------------- 7. Kitchen (3 Dec version, DINOv2)
if ($Kitchen) {
    $env:HJEPA_HOME = "$Repo\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = '1'; $env:MINARI_DATASETS_PATH = "$Repo\data\minari"
    Push-Location $Repo
    & $py -c "import gymnasium_robotics, minari" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Step 'Kitchen simulator'
        & $py -m pip install --no-deps gymnasium-robotics==1.4.2 pettingzoo==1.28.0 minari==0.6.0; Assert-Exit 'pip install kitchen'
    }
    if (-not (Test-Path "$Repo\data\minari\D4RL\kitchen\mixed-v2\data\main_data.hdf5")) {
        Write-Step 'Kitchen demonstrations (151 MB)'
        & $py -c "import minari; minari.download_dataset('D4RL/kitchen/mixed-v2')"; Assert-Exit 'kitchen data'
    }
    if (-not (Test-Path "$Repo\data\kitchen\dino224\z.npy")) {
        Write-Step 'render and encode the demonstrations'
        & $py experiments/kitchen/render_dataset.py --datasets D4RL/kitchen/mixed-v2 --size 224 --workers 4; Assert-Exit 'render'
        & $py experiments/kitchen/dino_latents.py; Assert-Exit 'encode'
    }
    Pop-Location
}
Write-Step 'RESTORE DONE'
