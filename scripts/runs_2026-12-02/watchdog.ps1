# Resource watchdog for machine B (2 Dec 2026). Attached to one job's PID by run_safe.ps1.
# Every $IntervalSec:
#   system RAM used  > $WarnRamPct -> warning in the log;  > $KillRamPct -> kill the job's process tree
#   GPU memory used  > $GpuKillPct for $GpuSustainChecks checks in a row -> kill the job's process tree
#   re-applies BelowNormal priority + CPU affinity to every process in the tree (catches new workers)
# Every $LogEverySec: RAM, job-tree RSS, GPU memory/temperature/utilisation to logs/watchdog_<date>.log.
# On exit writes logs/jobs/<Name>.peaks.json (peak system RAM %, peak tree RSS, peak GPU memory).
# Without -TargetPid it only monitors and logs (never kills anything).
param(
    [int]$TargetPid = 0,
    [string]$Name = 'job',
    [int]$IntervalSec = 10,
    [double]$WarnRamPct = 85,
    [double]$KillRamPct = 92,
    [double]$GpuKillPct = 95,
    [int]$GpuSustainChecks = 3,
    [int]$LogEverySec = 60,
    [long]$AffinityMask = 0xFFF,
    [string]$Repo = 'C:\hjepa'
)
$ErrorActionPreference = 'Continue'
$logDir = Join-Path $Repo 'logs'
$jobDir = Join-Path $logDir 'jobs'
New-Item -ItemType Directory -Force $jobDir | Out-Null
$log = Join-Path $logDir ("watchdog_{0}.log" -f (Get-Date -Format 'yyyy-MM-dd'))
$tag = if ($TargetPid) { "[$Name pid=$TargetPid]" } else { "[monitor]" }

function Write-Log($msg) {
    $line = "{0}  {1} {2}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $tag, $msg
    # Several watchdogs may share the file: retry on a sharing violation.
    for ($i = 0; $i -lt 5; $i++) { try { [IO.File]::AppendAllText($log, $line + "`r`n"); return } catch { Start-Sleep -Milliseconds 50 } }
}

# GlobalMemoryStatusEx: a direct Win32 call. The WMI query used before stalled for ~19 s under memory pressure
# (17:45 incident, 2 Dec), exactly when the watchdog is needed.
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class MemStat {
  [StructLayout(LayoutKind.Sequential)] public class MEMORYSTATUSEX {
    public uint dwLength = (uint)Marshal.SizeOf(typeof(MEMORYSTATUSEX)); public uint dwMemoryLoad;
    public ulong ullTotalPhys, ullAvailPhys, ullTotalPageFile, ullAvailPageFile, ullTotalVirtual, ullAvailVirtual, ullAvailExtendedVirtual; }
  [DllImport("kernel32.dll", SetLastError = true)] public static extern bool GlobalMemoryStatusEx([In, Out] MEMORYSTATUSEX m);
  public static double[] Get() { var m = new MEMORYSTATUSEX(); GlobalMemoryStatusEx(m);
    return new double[] { m.ullTotalPhys, m.ullAvailPhys }; }
}
'@ -ErrorAction SilentlyContinue

function Get-Ram {
    $v = [MemStat]::Get(); $tot = $v[0]; $free = $v[1]
    [pscustomobject]@{ pct = 100 * ($tot - $free) / $tot; usedGB = ($tot - $free) / 1GB; totGB = $tot / 1GB }
}

function Get-Gpu {
    try {
        $l = (& nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        $v = $l -split ',' | ForEach-Object { [double]$_.Trim() }
        [pscustomobject]@{ usedMB = $v[0]; totMB = $v[1]; pct = 100 * $v[0] / $v[1]; tempC = $v[2]; util = $v[3] }
    } catch { $null }
}

function Get-Tree([int]$root) {
    $all = Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId, WorkingSetSize, CreationDate -OperationTimeoutSec 5
    $byParent = @{}
    foreach ($p in $all) { $k = [int]$p.ParentProcessId; if (-not $byParent[$k]) { $byParent[$k] = @() }; $byParent[$k] += $p }
    $rootP = $all | Where-Object { $_.ProcessId -eq $root }
    if (-not $rootP) { return @() }
    $out = @($rootP); $queue = [Collections.Queue]::new(); $queue.Enqueue($root)
    while ($queue.Count) {
        $id = $queue.Dequeue()
        foreach ($c in $byParent[[int]$id]) {
            # PID reuse guard: a child must be newer than its parent.
            if ($c.CreationDate -ge $rootP.CreationDate) { $out += $c; $queue.Enqueue([int]$c.ProcessId) }
        }
    }
    $out
}

function Stop-Tree([int]$root, [string]$why) {
    Write-Log "KILL: $why -> taskkill /T /F /PID $root"
    & taskkill /T /F /PID $root 2>&1 | ForEach-Object { Write-Log "  $_" }
    Set-Content -Path (Join-Path $jobDir "$Name.killed.txt") -Value ("{0}  {1}" -f (Get-Date -Format s), $why)
}

$peak = [ordered]@{ name = $Name; pid = $TargetPid; started = (Get-Date -Format s); ram_pct = 0.0; ram_used_gb = 0.0; tree_rss_gb = 0.0; gpu_mem_mb = 0.0; gpu_pct = 0.0; gpu_temp_c = 0.0; killed = $null }
$lastLog = [datetime]::MinValue; $gpuHigh = 0; $warned = $false
Write-Log ("watchdog started (own pid $PID; warn RAM {0}%, kill RAM {1}%, kill GPU {2}% x{3}, every {4}s, affinity 0x{5:X})" -f $WarnRamPct, $KillRamPct, $GpuKillPct, $GpuSustainChecks, $IntervalSec, $AffinityMask)

# Handle on the target (pid reuse safe): the tree walk below also guards with CreationDate.
$targetProc = if ($TargetPid) { Get-Process -Id $TargetPid -ErrorAction SilentlyContinue } else { $null }
if ($targetProc) { [void]$targetProc.Handle }
while ($true) {
    if ($targetProc -and $targetProc.HasExited) { Write-Log "target exited"; break }
    # Fast path first (no WMI): kill on RAM before anything that can stall under memory pressure.
    $ram0 = Get-Ram
    if ($TargetPid -and $ram0.pct -gt $KillRamPct -and $targetProc -and -not $targetProc.HasExited) {
        $peak.ram_pct = [math]::Max($peak.ram_pct, [math]::Round($ram0.pct, 1))
        $peak.killed = "RAM {0:N1}% > {1}%" -f $ram0.pct, $KillRamPct; Stop-Tree $TargetPid $peak.killed; break
    }
    $alive = $true; $treeGB = 0.0
    if ($TargetPid) {
        $tree = @(Get-Tree $TargetPid)
        if ($tree.Count -eq 0) { $alive = $false }
        else {
            $treeGB = ($tree | Measure-Object WorkingSetSize -Sum).Sum / 1GB
            foreach ($t in $tree) {
                try {
                    $p = [Diagnostics.Process]::GetProcessById([int]$t.ProcessId)
                    if ($p.PriorityClass -ne 'BelowNormal' -and $p.PriorityClass -ne 'Idle') { $p.PriorityClass = 'BelowNormal' }
                    if ([long]$p.ProcessorAffinity -ne $AffinityMask) { $p.ProcessorAffinity = [IntPtr]$AffinityMask }
                } catch { }
            }
        }
    }
    if (-not $alive) { Write-Log "target exited"; break }

    $ram = Get-Ram; $gpu = Get-Gpu
    if ($ram.pct -gt $peak.ram_pct) { $peak.ram_pct = [math]::Round($ram.pct, 1); $peak.ram_used_gb = [math]::Round($ram.usedGB, 2) }
    if ($treeGB -gt $peak.tree_rss_gb) { $peak.tree_rss_gb = [math]::Round($treeGB, 2) }
    if ($gpu) {
        if ($gpu.usedMB -gt $peak.gpu_mem_mb) { $peak.gpu_mem_mb = $gpu.usedMB; $peak.gpu_pct = [math]::Round($gpu.pct, 1) }
        if ($gpu.tempC -gt $peak.gpu_temp_c) { $peak.gpu_temp_c = $gpu.tempC }
    }

    $now = Get-Date
    if (($now - $lastLog).TotalSeconds -ge $LogEverySec) {
        $g = if ($gpu) { "GPU {0:N0}/{1:N0} MB ({2:N1}%) {3}C util {4}%" -f $gpu.usedMB, $gpu.totMB, $gpu.pct, $gpu.tempC, $gpu.util } else { "GPU n/a" }
        Write-Log ("RAM {0:N1}% ({1:N1}/{2:N1} GB) tree {3:N2} GB | {4}" -f $ram.pct, $ram.usedGB, $ram.totGB, $treeGB, $g)
        $lastLog = $now
        $peak | ConvertTo-Json | Set-Content (Join-Path $jobDir "$Name.peaks.json")
    }

    if ($ram.pct -gt $WarnRamPct -and -not $warned) { Write-Log ("WARNING: RAM {0:N1}% > {1}%" -f $ram.pct, $WarnRamPct); $warned = $true }
    if ($ram.pct -le $WarnRamPct - 3) { $warned = $false }
    if ($TargetPid -and $ram.pct -gt $KillRamPct) {
        $peak.killed = "RAM {0:N1}% > {1}%" -f $ram.pct, $KillRamPct; Stop-Tree $TargetPid $peak.killed; break
    }
    if ($gpu -and $gpu.pct -gt $GpuKillPct) { $gpuHigh++ } else { $gpuHigh = 0 }
    if ($TargetPid -and $gpuHigh -ge $GpuSustainChecks) {
        $peak.killed = "GPU memory {0:N1}% > {1}% for {2} checks" -f $gpu.pct, $GpuKillPct, $gpuHigh; Stop-Tree $TargetPid $peak.killed; break
    }
    # Under pressure check every 2 s (RAM went 44 % -> 90 % in ~40 s on 2 Dec).
    $fast = ($ram.pct -gt 75) -or ($gpu -and $gpu.pct -gt 85)
    Start-Sleep -Seconds ($(if ($fast) { 2 } else { $IntervalSec }))
}
$peak.ended = (Get-Date -Format s)
$peak | ConvertTo-Json | Set-Content (Join-Path $jobDir "$Name.peaks.json")
Write-Log ("watchdog done. peaks: RAM {0}% tree {1} GB GPU {2} MB ({3}%) {4}C" -f $peak.ram_pct, $peak.tree_rss_gb, $peak.gpu_mem_mb, $peak.gpu_pct, $peak.gpu_temp_c)
