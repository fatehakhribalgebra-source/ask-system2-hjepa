# every 30 minutes: commit and push what the AntMaze comparison has so far (only its own folders)
param([string]$Repo, [int]$Minutes = 30)
$env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')
while ($true) {
  Start-Sleep -Seconds (60 * $Minutes)
  git -C $Repo add -A experiments/antmaze_compare results/antmaze_compare logs/antmaze_compare checkpoints/antmaze_compare
  git -C $Repo diff --cached --quiet
  if ($LASTEXITCODE) { git -C $Repo commit -q -m "AntMaze comparison: autosave $(Get-Date -Format 'yyyy-MM-dd HH:mm')" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" }
  git -C $Repo push -q origin antmaze-compare-2026-12-18 2>&1 | Select-Object -Last 2
  "$(Get-Date -Format HH:mm) pushed, exit $LASTEXITCODE"
}
