# S2 on level 2, 32-place ladder (pg_BAC), 50 tasks, seed 42. Finished runs are skipped, so it can be started again.
$py = "$HOME\Tools\miniforge3\envs\hjepa\python.exe"; $d = $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = '1'; $env:HJEPA_HOME = 'C:\hjepa\data'; $env:HOME = $HOME; $env:PYTHONUTF8 = '1'; $env:TQDM_DISABLE = '1'
$jobs = @(
  @('closed', 'learned', 'ind'), @('new', 'learned', 'ind'), @('original', 'learned', 'ind'),
  @('closed', 'fixed', 'ind'), @('new', 'fixed', 'ind'), @('original', 'fixed', 'ind'),
  @('closed', 'learned', 'life'), @('new', 'learned', 'life'), @('original', 'learned', 'life'))
foreach ($j in $jobs) {
  $log = "$d\run_$($j -join '_').log"
  & $py "$d\eval_l2.py" --maze $j[0] --seen $j[0] --belief $j[1] --memory $j[2] *> $log
  "$(Get-Date -Format HH:mm) $($j -join ' ') exit $LASTEXITCODE"
  Select-String -Path $log -Pattern '^RESULT|Error' | ForEach-Object Line
}

