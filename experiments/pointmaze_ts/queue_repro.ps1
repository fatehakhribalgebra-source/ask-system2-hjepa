# Reproduction queue for the released PointMaze-medium checkpoint: jobs run ONE AT A TIME (2 Dec incident),
# each through run_safe.ps1 (own watchdog). Restartable: a job whose results/<name>/logs.json exists is skipped.
#   pwsh -File scripts/runs_2026-12-02/run_safe.ps1 -Name queue_repro -NoWatchdog pwsh -NoProfile -File experiments/pointmaze_ts/queue_repro.ps1
$jobs = @(
    @{ Config = 'plan_gd'; Seed = 101; NEvals = 50; Tag = '_v2' },
    @{ Config = 'plan_gd'; Seed = 102; NEvals = 50; Tag = '_v2' },
    @{ Config = 'plan_gd_mpc'; Seed = 100; NEvals = 10; Tag = '_smoke2' },
    @{ Config = 'plan_gd_mpc'; Seed = 100; NEvals = 50; Tag = '_v2' },
    @{ Config = 'plan_gd_mpc'; Seed = 101; NEvals = 50; Tag = '_v2' },
    @{ Config = 'plan_gd_mpc'; Seed = 102; NEvals = 50; Tag = '_v2' }
)
$log = 'C:\hjepa\logs\queue_repro_2026-12-02.log'
function Write-Q($m) { "{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $m | Add-Content $log }
foreach ($j in $jobs) {
    $name = "ts_$($j.Config)_s$($j.Seed)_n$($j.NEvals)$($j.Tag)"
    if (Test-Path "C:\hjepa\results\pointmaze_ts\$name\logs.json") { Write-Q "skip $name (done)"; continue }
    for ($try = 0; $try -lt 60; $try++) {   # wait for the start gate (RAM/GPU free)
        try { $info = & C:\hjepa\experiments\pointmaze_ts\launch_plan.ps1 @j | ConvertFrom-Json; break }
        catch { Write-Q "wait: $($_.Exception.Message)"; Start-Sleep 30 }
    }
    if (-not $info) { Write-Q "gave up on $name"; continue }
    Write-Q "started $name pid $($info.pid)"
    while (Get-Process -Id $info.pid -ErrorAction SilentlyContinue) { Start-Sleep 10 }
    $sr = Select-String -Path $info.stdout -Pattern 'Success rate' | Select-Object -Last 1
    $killed = Test-Path "C:\hjepa\logs\jobs\$name.killed.txt"
    Write-Q "done $name : $($sr.Line) killed=$killed"
    $info = $null
}
Write-Q "queue finished"
