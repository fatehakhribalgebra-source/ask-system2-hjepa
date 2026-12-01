# Starts the fair AntMaze paired eval once the Kitchen runs are finished (user's choice, 1 Dec 2026):
# waits for '== NEXT DONE' in the Kitchen queue log, then for 10 minutes in a row with no experiments/kitchen process.
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo
$env:HJEPA_HOME = "$Repo\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = '1'
$PY = "$env:LOCALAPPDATA\miniconda3\envs\hjepa\python.exe"
"== waiting for Kitchen $(Get-Date -Format T)"
while (-not (Select-String -Path logs/next_queue_2026-12-01.log -Pattern 'NEXT DONE' -Quiet)) { Start-Sleep 60 }
$idle = 0
while ($idle -lt 10) {
    $k = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'experiments[/\]kitchen' }
    if ($k) { $idle = 0 } else { $idle++ }
    Start-Sleep 60
}
"== Kitchen finished, starting fair AntMaze eval $(Get-Date -Format T)"
& $PY experiments/run_queue.py scripts/runs_2026-12-01/queue_fair_antmaze.py --parallel 3
"== FAIR DONE $(Get-Date -Format T)"
