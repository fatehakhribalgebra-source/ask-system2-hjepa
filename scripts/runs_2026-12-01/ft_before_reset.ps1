# The machine is reset at 19:00 on 1 Dec. The queued 8k-step full fine-tune would not finish, so: let next_queue.ps1
# finish the LoRA run, kill its 8k fine-tune as soon as it starts, run a 3k-step fine-tune with a map check every 1k,
# and commit + push results after every check and a last time at 18:45 at the latest (ckpt.pt files are lost).
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo
$env:HJEPA_HOME = "$Repo\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = '1'
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
$PY = "$env:LOCALAPPDATA\miniconda3\envs\hjepa\python.exe"
$deadline = (Get-Date).Date.AddHours(18).AddMinutes(45)
$run = 'vjepa_ft_top64_l1_b1_3k'
function Save-Results($msg) {
    git add -- "results/kitchen/slow_svreg/$run" "logs/kitchen_$run.log" logs/next_queue_2026-12-01.log `
        logs/kitchen_vjepa_lora_top64_l1_b1.log results/kitchen/slow_svreg/vjepa_lora_top64_l1_b1 logs/ft_before_reset.log 2>$null
    git commit -q -m $msg 2>$null
    git pull --rebase -q 2>&1; git push -q 2>&1
    "pushed: $msg $(Get-Date -Format T)"
}
while (-not (Select-String -Path logs/next_queue_2026-12-01.log -Pattern 'vjepa_ft_top64_l1_b1' -Quiet)) { Start-Sleep 15 }
Start-Sleep 5
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'run vjepa_ft_top64_l1_b1(\s|$)' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force; "killed 8k fine-tune $($_.ProcessId)" }
Start-Sleep 5
Remove-Item -Recurse -Force results/kitchen/slow_svreg/vjepa_ft_top64_l1_b1 -ErrorAction SilentlyContinue
Save-Results 'LoRA top64 floor, 8k steps (1 Dec)'
"== $run $(Get-Date -Format T)"
$p = Start-Process $PY -ArgumentList @('experiments/kitchen/train_slow_svreg.py', '--encoder', 'vjepa_lora', '--lora-rank', '0',
    '--lr-trunk', '1e-5', '--floor', 'top64', '--D', '384', '--lam', '1', '--beta', '1', '--steps', '3000',
    '--eval-every', '1000', '--workers', '4', '--run', $run) -RedirectStandardOutput "logs/kitchen_$run.log" `
    -RedirectStandardError "logs/kitchen_$run.err.log" -NoNewWindow -PassThru
$seen = 0
while (-not $p.HasExited -and (Get-Date) -lt $deadline) {
    Start-Sleep 30
    $n = @(Select-String -Path "logs/kitchen_$run.log" -Pattern '"eval"' -ErrorAction SilentlyContinue).Count
    if ($n -gt $seen) { $seen = $n; Save-Results "Full fine-tune V-JEPA blocks 16-23, top64: map check $n of 3" }
}
Save-Results "Full fine-tune V-JEPA blocks 16-23, top64: final ($(if ($p.HasExited) {'finished'} else {'cut at 18:45'}))"
"== FT DONE $(Get-Date -Format T)"
