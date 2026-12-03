# Autosave for machine B (2 Dec 2026): every $Minutes, commit and push logs/ results/ scripts/ system2/
# experiments/ docs/ to the work branch. Files over $MaxMB are never committed: they are unstaged and added
# to .git/info/exclude so later cycles skip them too.
# Start detached (survives the Claude app restarting):
#   pwsh -File scripts/runs_2026-12-02/run_safe.ps1 -Name autopush -NoWatchdog -NoLimits -Command "pwsh -NoProfile -File scripts/runs_2026-12-02/autopush.ps1"
param(
    [int]$Minutes = 15,
    [string]$Branch = 'machine-b-2026-12-02',
    [string]$Repo = 'C:\hjepa',
    [int]$MaxMB = 50,
    [switch]$Once
)
$ErrorActionPreference = 'Continue'
$env:Path = "C:\Program Files\Git\cmd;C:\Program Files\GitHub CLI;$env:USERPROFILE\Tools\Git\cmd;$env:USERPROFILE\Tools\gh\bin;$env:Path"
if (-not $env:HOME) { $env:HOME = $env:USERPROFILE }
Set-Location $Repo
$dirs = @('logs', 'results', 'scripts', 'system2', 'experiments', 'docs')
$log = Join-Path $Repo ("logs\autopush_{0}.log" -f (Get-Date -Format 'yyyy-MM-dd'))
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null

function Write-Log($msg) { "{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg | Add-Content -Path $log -Encoding utf8 }

function Invoke-Git {
    # Retries while another git process holds index.lock (a manual commit running at the same time).
    for ($i = 0; $i -lt 6; $i++) {
        $out = & git @args 2>&1
        $code = $LASTEXITCODE
        if ($code -eq 0 -or -not ($out -match 'index\.lock')) { return @{ code = $code; out = ($out -join "`n") } }
        Start-Sleep -Seconds 10
    }
    return @{ code = $code; out = ($out -join "`n") }
}

Write-Log "autopush started (pid $PID, every $Minutes min, branch $Branch, max $MaxMB MB)"
while ($true) {
    try {
        $cur = (& git rev-parse --abbrev-ref HEAD).Trim()
        if ($cur -ne $Branch) {
            Write-Log "skip: on branch '$cur', not '$Branch'"
        } else {
            $existing = $dirs | Where-Object { Test-Path $_ }
            $r = Invoke-Git add -A -- @existing
            if ($r.code -ne 0) { Write-Log "git add failed: $($r.out)" }
            # Keep big files out of git.
            $staged = & git diff --cached --name-only --diff-filter=AM
            foreach ($f in $staged) {
                if ((Test-Path -LiteralPath $f) -and ((Get-Item -LiteralPath $f).Length -gt $MaxMB * 1MB)) {
                    & git reset -q -- "$f" 2>&1 | Out-Null
                    $ex = '.git\info\exclude'
                    if (-not (Select-String -Path $ex -SimpleMatch "/$f" -Quiet -ErrorAction SilentlyContinue)) { Add-Content $ex "/$f" }
                    Write-Log ("excluded large file ({0:N0} MB): {1}" -f ((Get-Item -LiteralPath $f).Length / 1MB), $f)
                }
            }
            & git diff --cached --quiet
            if ($LASTEXITCODE -ne 0) {
                $n = (& git diff --cached --name-only | Measure-Object).Count
                $r = Invoke-Git commit -q -m ("machine B autosave {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm'))
                if ($r.code -eq 0) { Write-Log "committed $n file(s)" } else { Write-Log "commit failed: $($r.out)" }
            }
            # Push whenever local is ahead (also covers manual commits not pushed yet).
            $ahead = & git rev-list --count "origin/$Branch..HEAD" 2>$null
            if ($LASTEXITCODE -ne 0 -or [int]$ahead -gt 0) {
                $r = Invoke-Git push -q -u origin $Branch
                if ($r.code -eq 0) { Write-Log "pushed" } else { Write-Log "push failed: $($r.out)" }
            }
        }
    } catch { Write-Log "error: $_" }
    if ($Once) { break }
    Start-Sleep -Seconds ($Minutes * 60)
}
