# Floor sweep on the frozen V-JEPA trunk (paper's two-stage head), minutes per run.
# Why: the paper's sliced floor collapsed the head to ~1 dim (vjepa_frozen_svreg_l1: eff. dim 1.2, gripper 0.52), the
# full spectral floor made LoRA latents jittery (J 4.5). topM floors only the M largest eigen-directions.
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo
$env:HJEPA_HOME = "$Repo\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = '1'
$PY = "$env:LOCALAPPDATA\miniconda3\envs\hjepa\python.exe"
$runs = @()
foreach ($lam in '1', '10') {
    foreach ($f in @(@{floor = 'top16'; D = '384'}, @{floor = 'top32'; D = '384'}, @{floor = 'top64'; D = '384'}, @{floor = 'spectral'; D = '128'})) {
        $runs += @{run = "vjf_$($f.floor)_D$($f.D)_l$lam"; args = @('--floor', $f.floor, '--D', $f.D, '--lam', $lam)}
    }
}
foreach ($r in $runs) {
    "== $($r.run) $(Get-Date -Format T)"
    & $PY experiments/kitchen/train_slow_svreg.py --encoder vjepa_frozen --variant svreg @($r.args) --steps 10000 --eval-every 5000 --workers 2 --run $r.run *> "logs/kitchen_$($r.run).log"
    "exit $LASTEXITCODE"
}
"== SWEEP DONE $(Get-Date -Format T)"
