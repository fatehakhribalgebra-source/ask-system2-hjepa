# Copied from tools/setup_hjepa.ps1 @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
# Set up H-JEPA for training on a fresh Windows machine without admin (11 Dec 2026).
#   Python 3.11 (python.org installer, per user, into %USERPROFILE%\py311), upstream H-JEPA at BASE_COMMIT with our patch
#   and new files, venv .venv-hjepa with torch cu128.   Run from the repo root:  pwsh tools\setup_hjepa.ps1
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:Path += ";C:\Program Files\Git\cmd"
$repo = (Get-Location).Path
$py311 = "$env:USERPROFILE\py311\python.exe"

if (-not (Test-Path $py311)) {
    Write-Host "== Python 3.11"
    $inst = Join-Path $env:TEMP "python-3.11.9-amd64.exe"
    Invoke-WebRequest https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe -OutFile $inst -UseBasicParsing
    Start-Process $inst -Wait -ArgumentList '/quiet', 'InstallAllUsers=0', "TargetDir=$env:USERPROFILE\py311", 'PrependPath=0', 'Include_launcher=0', 'Include_test=0', 'Shortcuts=0', 'AssociateFiles=0'
}
& $py311 --version

if (-not (Test-Path "$repo\H-JEPA\.git")) {
    Write-Host "== H-JEPA clone"
    git -c core.longpaths=true clone -q https://github.com/kevinghst/H-JEPA.git "$repo\H-JEPA"
}
Push-Location "$repo\H-JEPA"
$base = (Get-Content "$repo\hjepa_changes\BASE_COMMIT.txt").Trim()
git checkout -q -f $base
git clean -fdq
git apply --whitespace=nowarn "$repo\hjepa_changes\hjepa_modified_files.patch"
Copy-Item -Recurse -Force "$repo\hjepa_changes\new_files\h_jepa\*" "$repo\H-JEPA\h_jepa\"
git status --short | Select-Object -First 40
Pop-Location

if (-not (Test-Path "$repo\.venv-hjepa\Scripts\python.exe")) { & $py311 -m venv "$repo\.venv-hjepa" }
$vpy = "$repo\.venv-hjepa\Scripts\python.exe"
& $vpy -m pip install -q --upgrade pip
Push-Location "$repo\H-JEPA"
& $vpy -m pip install -q -e ".[train,env]" --extra-index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { & $vpy -m pip install -q -e ".[train,env]" --extra-index-url https://download.pytorch.org/whl/cu128 }
Pop-Location
& $vpy -m pip install -q psutil pywin32 hdf5plugin
& $vpy -c "import torch, mujoco; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', 'mujoco', mujoco.__version__)"
Write-Host "== SETUP DONE"
