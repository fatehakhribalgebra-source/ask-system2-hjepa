# Last runs before the 19:00 reset (1 Dec):
#  A. best head (frozen V-JEPA + causal EMA features + top64) with REAL Slow SVReg (slow channels + gated predictor);
#     the 'best so far' run used --variant svreg, which breaks the rule that every model uses Slow SVReg.
#  B. after the 3k fine-tune: 1k-step fine-tune with a map check every 250 steps -- when is the content lost?
# Results are committed and pushed after every map check and at 18:45 at the latest.
$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Repo
$env:HJEPA_HOME = "$Repo\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = '1'
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
$PY = "$env:LOCALAPPDATA\miniconda3\envs\hjepa\python.exe"
$deadline = (Get-Date).Date.AddHours(18).AddMinutes(45)
$A = 'vjf_ema05_slow_top64_D384_l1_b1'; $B = 'vjepa_ft_top64_l1_b1_1k_e250'
$paths = @("results/kitchen/slow_svreg/$A", "logs/kitchen_$A.log", "results/kitchen/slow_svreg/$B", "logs/kitchen_$B.log",
    'results/kitchen/slow_svreg/vjepa_ft_top64_l1_b1_3k', 'logs/kitchen_vjepa_ft_top64_l1_b1_3k.log')
function Save-Results($msg) {
    foreach ($p in $paths) { if (Test-Path $p) { git add -- $p } }
    git commit -q -m $msg 2>&1 | Out-Null
    git pull --no-rebase --no-edit -q 2>&1        # merge: no autostash reset, which fails on logs Windows keeps open
    git push -q 2>&1
    $ahead = git rev-list --count '@{u}..HEAD'
    "$(Get-Date -Format T) $msg -> $(if ($ahead -eq '0') {'pushed'} else {"NOT pushed ($ahead ahead)"})"
}
function Get-Run($name) { Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "run $name(\s|$)" } }
function Start-Run($name, $runArgs) {
    "== $name $(Get-Date -Format T)"
    Start-Process $PY -ArgumentList (@('experiments/kitchen/train_slow_svreg.py') + $runArgs + @('--run', $name)) `
        -RedirectStandardOutput "logs/kitchen_$name.log" -RedirectStandardError "logs/kitchen_$name.err.log" -NoNewWindow -PassThru
}
$doneA = Select-String -Path "logs/kitchen_$A.log" -Pattern 'done in' -Quiet -ErrorAction SilentlyContinue
if (-not (Get-Run $A) -and -not $doneA) { $pa = Start-Run $A @('--encoder', 'vjepa_frozen', '--feat-suffix', '_ema05', '--variant', 'slow_svreg', '--floor', 'top64',
    '--D', '384', '--lam', '1', '--beta', '1', '--steps', '10000', '--eval-every', '5000', '--workers', '2') }
$seen = -1
$logs = "logs/kitchen_$A.log", "logs/kitchen_$B.log", 'logs/kitchen_vjepa_ft_top64_l1_b1_3k.log'
function Save-IfNew { $n = @(Select-String -Path @($logs | Where-Object { Test-Path $_ }) -Pattern '"eval"' -ErrorAction SilentlyContinue).Count
    if ($n -ne $script:seen) { $script:seen = $n; Save-Results "Last runs before reset: 3k fine-tune, Slow SVReg EMA head, 1k fine-tune curve ($n map checks)" } }
while ((Get-Run 'vjepa_ft_top64_l1_b1_3k') -and (Get-Date) -lt $deadline) { Save-IfNew; Start-Sleep 30 }
Save-IfNew
if ((Get-Date) -lt $deadline.AddMinutes(-20)) {
    $pb = Start-Run $B @('--encoder', 'vjepa_lora', '--lora-rank', '0', '--lr-trunk', '1e-5', '--floor', 'top64', '--D', '384',
        '--lam', '1', '--beta', '1', '--steps', '1000', '--eval-every', '250', '--workers', '4')
}
while (((Get-Run $A) -or (Get-Run $B)) -and (Get-Date) -lt $deadline) { Save-IfNew; Start-Sleep 30 }
Save-Results "Last runs before reset: final ($(if ((Get-Run $A) -or (Get-Run $B)) {'cut at 18:45'} else {'finished'}))"
"== FINAL DONE $(Get-Date -Format T)"
