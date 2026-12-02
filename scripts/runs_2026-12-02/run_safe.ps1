# Safe launcher for machine B (2 Dec 2026). Starts a long job detached from the Claude app (WMI
# Win32_Process.Create: the job's parent is the WMI service, so it survives the app restarting), at
# BelowNormal priority, with CPU affinity leaving 2 physical cores (4 logical CPUs) free, stdout/stderr in
# logs/, and a detached watchdog.ps1 attached to its PID.
#
#   pwsh -File scripts/runs_2026-12-02/run_safe.ps1 -Name smoke_x python experiments/foo.py --steps 100
#   pwsh -File scripts/runs_2026-12-02/run_safe.ps1 -Name autopush -NoWatchdog pwsh -NoProfile -File scripts/runs_2026-12-02/autopush.ps1
#
# "python" in the command is the hjepa env's python (its folders come first on PATH).
# Writes logs/jobs/<Name>.json (pids, log paths). Stop a job:  taskkill /T /F /PID <pid from that json>
[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Mandatory)] [string]$Name,
    [string]$Cwd = 'C:\hjepa',
    [switch]$NoWatchdog,
    [double]$WarnRamPct = 85,
    [double]$KillRamPct = 92,
    [double]$GpuKillPct = 95,
    [int]$FreeCores = 2,
    [string[]]$SetEnv = @(),   # extra env vars for the job, e.g. -SetEnv TS_STATES_ONLY=1,TS_DATA_PATH=C:\x
    [double]$MaxStartRamPct = 70,   # refuse to start while the machine is already this full (2 Dec incident:
    [double]$MaxStartGpuPct = 50,   # four jobs stacked on one GPU, VRAM spilled into RAM)
    [switch]$Force,
    [Parameter(ValueFromRemainingArguments)] [string[]]$Command
)
$ErrorActionPreference = 'Stop'
if (-not $Command) { throw 'no command given' }
$cmdLine = $Command -join ' '
$repo = 'C:\hjepa'

if (-not $Force -and -not $NoWatchdog) {
    $os = Get-CimInstance Win32_OperatingSystem
    $ramPct = 100 * (1 - $os.FreePhysicalMemory / $os.TotalVisibleMemorySize)
    $g = (& nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | Select-Object -First 1) -split ','
    $gpuPct = 100 * [double]$g[0] / [double]$g[1]
    if ($ramPct -gt $MaxStartRamPct -or $gpuPct -gt $MaxStartGpuPct) {
        throw ("not starting '{0}': RAM {1:N1}% (max {2}) GPU {3:N1}% (max {4}). Wait for running jobs, or -Force." -f $Name, $ramPct, $MaxStartRamPct, $gpuPct, $MaxStartGpuPct)
    }
}
$envDir = "$env:USERPROFILE\Tools\miniforge3\envs\hjepa"
$jobDir = Join-Path $repo 'logs\jobs'
New-Item -ItemType Directory -Force $jobDir | Out-Null
$ts = Get-Date -Format 'yyyy-MM-dd_HHmmss'
$out = Join-Path $repo "logs\${Name}_$ts.out.log"
$err = Join-Path $repo "logs\${Name}_$ts.err.log"

# Affinity: leave $FreeCores physical cores free (SMT siblings are adjacent logical CPUs).
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$tpc = [int]($cpu.NumberOfLogicalProcessors / $cpu.NumberOfCores)
$nUse = [Environment]::ProcessorCount - $FreeCores * $tpc
if ($nUse -lt 1) { $nUse = 1 }
$mask = [long]([math]::Pow(2, $nUse) - 1)

$wrapper = Join-Path $jobDir "${Name}_$ts.cmd"
@"
@echo off
set "HJEPA_HOME=$repo\data"
set "HOME=$env:USERPROFILE"
set "USERPROFILE=$env:USERPROFILE"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=$Name"
set "PATH=$envDir;$envDir\Library\bin;$envDir\Scripts;$env:USERPROFILE\Tools\Git\cmd;$env:USERPROFILE\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"
$(($SetEnv | ForEach-Object { "set `"$_`"" }) -join "`r`n")
cd /d "$Cwd"
echo [%DATE% %TIME%] start: $($cmdLine -replace '%','%%') 1>>"$out"
$cmdLine 1>>"$out" 2>>"$err"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"$out"
"@ | Set-Content -Path $wrapper -Encoding ascii

function Start-Detached([string]$line, [string]$dir) {
    # PriorityClass 16384 = BELOW_NORMAL (inherited by children); ShowWindow 0 = hidden.
    $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ PriorityClass = [uint32]16384; ShowWindow = [uint16]0 }
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $line; CurrentDirectory = $dir; ProcessStartupInformation = $si }
    if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed ($($r.ReturnValue)): $line" }
    [int]$r.ProcessId
}

$jobPid = Start-Detached "cmd.exe /d /c `"$wrapper`"" $Cwd
try { (Get-Process -Id $jobPid).ProcessorAffinity = [IntPtr]$mask } catch { }

$wdPid = $null
if (-not $NoWatchdog) {
    $pwsh = 'C:\Program Files\PowerShell\7\pwsh.exe'
    $wd = Join-Path $repo 'scripts\runs_2026-12-02\watchdog.ps1'
    $wdLine = "`"$pwsh`" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$wd`" -TargetPid $jobPid -Name $Name -AffinityMask $mask -WarnRamPct $WarnRamPct -KillRamPct $KillRamPct -GpuKillPct $GpuKillPct"
    $wdPid = Start-Detached $wdLine $repo
}

$info = [ordered]@{ name = $Name; pid = $jobPid; watchdog_pid = $wdPid; command = $cmdLine; cwd = $Cwd; started = (Get-Date -Format s);
    affinity = ('0x{0:X}' -f $mask); stdout = $out; stderr = $err; wrapper = $wrapper; stop = "taskkill /T /F /PID $jobPid" }
$info | ConvertTo-Json | Set-Content (Join-Path $jobDir "$Name.json")
$info | ConvertTo-Json
