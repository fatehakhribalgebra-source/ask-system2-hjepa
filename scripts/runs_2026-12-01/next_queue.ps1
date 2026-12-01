# Next runs after the floor sweep (1 Dec afternoon).
# Sweep: topM floors on the frozen trunk give J ~2.8 but lose content (gripper ~0.70, kettle quat ~0.45-0.51 vs 0.78/0.76
# on the raw features). Raw features: J 5.5; a causal EMA (a=0.5) alone gives J 3.4 with no content loss.
#  1. frozen trunk + EMA features + topM head  (does temporal integration in the input close the gap?)
#  2. LoRA on blocks 16-23 with the top64 floor (LoRA kept more content than any head: gripper 0.76, kettle quat 0.61)
#  3. S2 full fine-tune of blocks 16-23 from the pretrained weights (--lora-rank 0, encoder lr 1e-5), same floor
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo
$env:HJEPA_HOME = "$Repo\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = '1'
$PY = "$env:LOCALAPPDATA\miniconda3\envs\hjepa\python.exe"
function Invoke-Run($name, $runArgs) {
    "== $name $(Get-Date -Format T)"
    & $PY experiments/kitchen/train_slow_svreg.py @runArgs --run $name *> "logs/kitchen_$name.log"
    "exit $LASTEXITCODE"
}
"== EMA feature cache $(Get-Date -Format T)"
& $PY experiments/kitchen/cache_feature_ema.py --grid 2 --a 0.5
while (-not (Select-String -Path logs/frozen_floor_sweep.log -Pattern 'SWEEP DONE' -Quiet)) { Start-Sleep 30 }
foreach ($fl in 'top64', 'top16') {
    Invoke-Run "vjf_ema05_${fl}_D384_l1" @('--encoder', 'vjepa_frozen', '--feat-suffix', '_ema05', '--variant', 'svreg',
        '--floor', $fl, '--D', '384', '--lam', '1', '--steps', '10000', '--eval-every', '5000', '--workers', '2')
}
while (-not (Select-String -Path logs/kitchen_queue_2026-12-01.log -Pattern 'QUEUE DONE' -Quiet)) { Start-Sleep 60 }
Invoke-Run 'vjepa_lora_top64_l1_b1' @('--encoder', 'vjepa_lora', '--floor', 'top64', '--D', '384', '--lam', '1',
    '--beta', '1', '--steps', '8000', '--eval-every', '2000', '--workers', '4')
Invoke-Run 'vjepa_ft_top64_l1_b1' @('--encoder', 'vjepa_lora', '--lora-rank', '0', '--lr-trunk', '1e-5', '--floor', 'top64',
    '--D', '384', '--lam', '1', '--beta', '1', '--steps', '8000', '--eval-every', '2000', '--workers', '4')
"== NEXT DONE $(Get-Date -Format T)"
