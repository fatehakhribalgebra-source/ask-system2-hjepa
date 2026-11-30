# Wait for the V-JEPA LoRA runner (vjepa_lora.ps1) to finish, then commit its logs/metrics and push math-approach.
param([int]$RunnerPid = 26868)
$env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')
Set-Location "$PSScriptRoot\..\.."
try { Wait-Process -Id $RunnerPid -ErrorAction Stop } catch {}
git add logs results
git commit -q -m "V-JEPA LoRA runs finished (beta 1/30 and beta 1): logs + metrics"
git push origin math-approach *> logs/push_when_done.log
