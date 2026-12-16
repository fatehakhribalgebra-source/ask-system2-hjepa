# Commits and pushes the Push-T code, logs, results and fp16 checkpoints every 30 minutes (lab PCs wipe on restart).
# Only ever pushes the branch below; stops by itself after -Hours.
param([double]$Hours = 14, [int]$EveryMinutes = 30)
$branch = 'pusht-content-geometry-2026-12-16'
$env:PATH = "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\TeamFoundation\Team Explorer\Git\cmd;$env:USERPROFILE\tools\gh\bin;$env:PATH"
$env:GIT_TERMINAL_PROMPT = '0'
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
$end = (Get-Date).AddHours($Hours)
while ((Get-Date) -lt $end) {
    if ((git branch --show-current) -ne $branch) { "wrong branch, stopping"; exit 1 }
    foreach ($p in 'experiments/pusht', 'results/pusht', 'checkpoints/pusht', 'scripts/runs_2026-12-16', '.gitignore') { if (Test-Path $p) { git add $p 2>$null } }
    git diff --cached --quiet
    if ($LASTEXITCODE) {
        git commit -q -m "Push-T: autosave $(Get-Date -Format 'yyyy-MM-dd HH:mm')`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    }
    git push -q origin "HEAD:refs/heads/$branch" 2>&1
    "$(Get-Date -Format HH:mm:ss) push exit $LASTEXITCODE at $(git rev-parse --short HEAD)"
    Start-Sleep -Seconds ($EveryMinutes * 60)
}
