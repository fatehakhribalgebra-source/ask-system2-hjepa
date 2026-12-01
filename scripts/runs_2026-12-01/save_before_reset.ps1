# Replaces the save loop of ft_before_reset.ps1 (its first save failed: git add with a missing path adds nothing, and
# pull --rebase refuses while logs are being written). Adds only existing paths, autostashes, checks the push.
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
$deadline = (Get-Date).Date.AddHours(18).AddMinutes(45)
$run = 'vjepa_ft_top64_l1_b1_3k'
$paths = @("results/kitchen/slow_svreg/$run", "logs/kitchen_$run.log", "logs/kitchen_$run.err.log",
    'logs/next_queue_2026-12-01.log', 'logs/kitchen_vjepa_lora_top64_l1_b1.log',
    'results/kitchen/slow_svreg/vjepa_lora_top64_l1_b1', 'logs/ft_before_reset.log')
# not its own log: Windows keeps it open, and the autostash reset then fails on it
function Save-Results($msg) {
    foreach ($p in $paths) { if (Test-Path $p) { git add -- $p } }
    git commit -q -m $msg 2>&1 | Out-Null
    git pull --rebase --autostash -q 2>&1
    git push -q 2>&1
    $ahead = git rev-list --count '@{u}..HEAD'
    "$(Get-Date -Format T) $msg -> $(if ($ahead -eq '0') {'pushed'} else {"NOT pushed ($ahead ahead)"})"
}
Save-Results 'LoRA top64 floor, 8k steps (1 Dec)'
$seen = 0
$py = { Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "run $run" } }
while ((& $py) -and (Get-Date) -lt $deadline) {
    Start-Sleep 30
    $n = @(Select-String -Path "logs/kitchen_$run.log" -Pattern '"eval"' -ErrorAction SilentlyContinue).Count
    if ($n -gt $seen) { $seen = $n; Save-Results "Full fine-tune V-JEPA blocks 16-23, top64: map check $n of 3" }
}
Save-Results "Full fine-tune V-JEPA blocks 16-23, top64: final ($(if (& $py) {'cut at 18:45'} else {'finished'}))"
"== SAVE DONE $(Get-Date -Format T)"
