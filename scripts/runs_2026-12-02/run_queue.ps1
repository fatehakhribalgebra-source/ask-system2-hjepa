# Generic job queue for machine B: each job runs through run_safe.ps1 (own watchdog, start gate), at most
# $Parallel at a time. Restartable: a job is skipped when its -Done file exists.
# Jobs file: one job per line, "name | done-file (relative to C:\hjepa) | command ...". Lines starting with # are skipped.
#   pwsh -File scripts/runs_2026-12-02/run_safe.ps1 -Name q_dev -NoWatchdog pwsh -NoProfile -File scripts/runs_2026-12-02/run_queue.ps1 -Jobs <file> -Parallel 2
param([Parameter(Mandatory)][string]$Jobs, [int]$Parallel = 2, [string]$Log = '')
Set-Location C:\hjepa
if (-not $Log) { $Log = "C:\hjepa\logs\queue_{0}_{1}.log" -f [IO.Path]::GetFileNameWithoutExtension($Jobs), (Get-Date -Format 'yyyy-MM-dd') }
function Write-Q($m) { "{0}  {1}" -f (Get-Date -Format 'HH:mm:ss'), $m | Add-Content $Log }
$todo = [Collections.Generic.Queue[object]]::new()
foreach ($l in Get-Content $Jobs) {
    if (-not $l.Trim() -or $l.TrimStart().StartsWith('#')) { continue }
    $p = $l -split '\|', 3 | ForEach-Object { $_.Trim() }
    $todo.Enqueue(@{ name = $p[0]; done = $p[1]; cmd = $p[2] })
}
$running = @{}
Write-Q "queue start: $($todo.Count) jobs, parallel $Parallel"
while ($todo.Count -or $running.Count) {
    foreach ($k in @($running.Keys)) {
        # a process HANDLE, not the pid: Windows reuses pids quickly (2 Dec: a finished job's pid was reused and
        # the queue waited on an unrelated process for 30 min)
        if (-not $running[$k].proc -or $running[$k].proc.HasExited) {
            $killed = Test-Path "C:\hjepa\logs\jobs\$k.killed.txt"
            $ok = Test-Path (Join-Path 'C:\hjepa' $running[$k].done)
            Write-Q "finished $k ok=$ok killed=$killed"
            $running.Remove($k)
        }
    }
    while ($todo.Count -and $running.Count -lt $Parallel) {
        $j = $todo.Peek()
        if (Test-Path (Join-Path 'C:\hjepa' $j.done)) { [void]$todo.Dequeue(); Write-Q "skip $($j.name) (done)"; continue }
        try {
            $info = & C:\hjepa\scripts\runs_2026-12-02\run_safe.ps1 -Name $j.name ($j.cmd -split ' ') | ConvertFrom-Json
            [void]$todo.Dequeue()
            $proc = Get-Process -Id $info.pid -ErrorAction SilentlyContinue
            if ($proc) { [void]$proc.Handle }   # open the handle now, so HasExited stays valid after the pid is reused
            $running[$j.name] = @{ pid = $info.pid; proc = $proc; done = $j.done }
            Write-Q "started $($j.name) pid $($info.pid)"
        } catch { Write-Q "wait ($($j.name)): $($_.Exception.Message)"; break }
    }
    $beat = ($beat + 1) % 15
    if ($beat -eq 0) { Write-Q ("heartbeat: running {0}; {1} queued" -f (($running.Keys | Sort-Object) -join ','), $todo.Count) }
    Start-Sleep 20
}
Write-Q "queue finished"
