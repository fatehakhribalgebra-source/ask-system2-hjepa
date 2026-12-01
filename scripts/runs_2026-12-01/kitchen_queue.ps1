# Kitchen encoder runs for 1 Dec 2026, started after rebuild_kitchen.ps1 finishes. Logs: logs/kitchen_<run>.log
# 1-2: the Content-Geometry paper's "two-stage" (frozen SG trunk = whole V-JEPA 2.1, fresh head + predictor with
#      SVReg, head SVReg weight 1 as on Cube; Table 6 / C.4 / Table 9: J 1.16, rho 0.86 on Cube). Minutes each.
# 3:   the planned V-JEPA LoRA run with slowness weight 1 (HANDOFF_2026-11-30 decision tree).
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo
$env:HJEPA_HOME = "$Repo\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = '1'
$PY = "$env:LOCALAPPDATA\miniconda3\envs\hjepa\python.exe"
$Log = "$Repo\logs\rebuild_2026-12-01.log"
while (-not (Select-String -Path $Log -Pattern '== REBUILD DONE' -Quiet)) { Start-Sleep 60 }

"== cache top features $(Get-Date -Format T)"
& $PY experiments/kitchen/cache_vjepa_top.py --k 16 --grid 2 *> logs/kitchen_cache_top_g2.log

$runs = @(
    @{run = 'vjepa_frozen_svreg_l1'; args = @('--encoder', 'vjepa_frozen', '--variant', 'svreg', '--floor', 'sliced', '--lam', '1', '--D', '384', '--steps', '20000', '--eval-every', '5000')},
    @{run = 'vjepa_frozen_slow_l1_b1'; args = @('--encoder', 'vjepa_frozen', '--variant', 'slow_svreg', '--floor', 'sliced', '--lam', '1', '--beta', '1.0', '--D', '384', '--steps', '20000', '--eval-every', '5000')},
    @{run = 'vjepa_lora_spectral128_b1'; args = @('--encoder', 'vjepa_lora', '--floor', 'spectral', '--D', '128', '--beta', '1.0', '--steps', '8000', '--eval-every', '2000')}
)
foreach ($r in $runs) {
    "== $($r.run) $(Get-Date -Format T)"
    & $PY experiments/kitchen/train_slow_svreg.py @($r.args) --workers 4 --run $r.run *> "logs/kitchen_$($r.run).log"
    "exit $LASTEXITCODE"
}
"== QUEUE DONE $(Get-Date -Format T)"
