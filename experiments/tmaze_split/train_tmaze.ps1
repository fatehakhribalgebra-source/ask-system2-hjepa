# Copied from tools/train_tmaze.ps1 @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
# Train the 64 px split-latent H-JEPA on the T-maze data under the RAM guard (protocol 4.2b; run sheet T6).
#   pwsh tools\train_tmaze.ps1 -Smoke                 # 300-step smoke run, 2 val batches
#   pwsh tools\train_tmaze.ps1                        # full run (resumes from the last 1000-step checkpoint)
#   pwsh tools\train_tmaze.ps1 -Extra "loader.batch_size=32","trainer.accumulate_grad_batches=4"
# Peak host RAM, minimum free RAM and peak GPU memory are logged by tools\ram_guard.py to logs\train_<name>.log.
param(
    [switch]$Smoke,
    [string]$Config = "tmaze_split_l3",
    [double]$CapGB = 18,
    [double]$MinFreeGB = 5,
    [string[]]$Extra = @()
)
$repo = Split-Path -Parent $PSScriptRoot
$env:HJEPA_HOME = "$env:USERPROFILE\hjepa_home"
$env:HOME = $env:USERPROFILE
$env:PYTHONUTF8 = "1"
$vpy = "$repo\.venv-hjepa\Scripts\python.exe"
New-Item -ItemType Directory -Force "$repo\logs" | Out-Null
$name = if ($Smoke) { "${Config}_smoke" } else { $Config }
$args_ = @("main_hjepa.py", "--config-name", $Config)
if ($Smoke) { $args_ += @("++trainer.max_steps=300", "trainer.limit_val_batches=2", "output_model_name=${Config}_smoke") }
$args_ += $Extra
Push-Location "$repo\H-JEPA\h_jepa"
& $vpy "$repo\tools\ram_guard.py" --cap-gb $CapGB --min-free-gb $MinFreeGB --log "$repo\logs\train_$name.log" -- $vpy @args_ 2>&1 | Tee-Object -FilePath "$repo\logs\train_$name.out" -Append
Pop-Location
