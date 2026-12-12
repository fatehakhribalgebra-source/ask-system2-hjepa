# Copied from tools/push_metrics_loop.ps1 @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
# Every 2 h (run sheet): copy the training metrics + RAM-guard log into results/train_tmaze and push, until the run ends.
param([string]$Run = "tmaze_split_l3", [int]$EverySec = 7200)
$repo = Split-Path -Parent $PSScriptRoot
$env:Path += ";C:\Program Files\Git\cmd"
Set-Location $repo
function Push-Metrics([string]$why) {
    $f = Get-ChildItem "$env:USERPROFILE\hjepa_home\ckpts\ant\$Run" -Recurse -Filter metrics.csv | Sort-Object LastWriteTime | Select-Object -Last 1
    if ($f) { Copy-Item $f.FullName "results\train_tmaze\full_metrics.csv" -Force }
    Copy-Item "logs\train_$Run.log" "results\train_tmaze\train_${Run}_guard.log" -Force
    git add results/train_tmaze
    git commit -q -m "T6 full run: metrics ($why, $(Get-Date -Format 'HH:mm'))"
    git push -q 2>&1
}
$log = "logs\train_$Run.log"   # the guard appends: earlier runs' end lines are already there
$endsBefore = @(Select-String -Path $log -Pattern "PEAK_TREE_RSS_GB").Count
while ($true) {
    $deadline = (Get-Date).AddSeconds($EverySec)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep 60
        if (@(Select-String -Path $log -Pattern "PEAK_TREE_RSS_GB").Count -gt $endsBefore) { Push-Metrics "run ended"; exit 0 }
    }
    Push-Metrics "2-hourly"
}
