# Waits for a result file, then runs a job list through run_queue.ps1 (4 Dec 2026).
param([Parameter(Mandatory)][string]$After, [Parameter(Mandatory)][string]$Jobs)
Set-Location C:\hjepa
while (-not (Test-Path $After)) { Start-Sleep 15 }
& C:\hjepa\scripts\runs_2026-12-02\run_queue.ps1 -Jobs $Jobs -Parallel 1
