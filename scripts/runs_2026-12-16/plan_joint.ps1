# Waits for a joint model's training, then the standard planning test; goals twice as far only if the standard test is near 100 %.
param([string]$Tag)
Set-Location $PSScriptRoot\..\..
$py='..\.venv\Scripts\python.exe'; $log="results\pusht\logs\$Tag.log"
while(-not (Select-String -Path $log -Pattern "^END $Tag" -Quiet)){
  if(-not (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "world_model.py --tag $Tag( |$)" })){
    Start-Sleep 5; if(-not (Select-String -Path $log -Pattern "^END $Tag" -Quiet)){ 'training stopped early'; Get-Content $log -Tail 8; exit 1 } }
  Start-Sleep 20 }
Start-Sleep 5
function Test-Plan($model,$cost,$goal,$name){
  & $py -W ignore experiments\pusht\plan.py --model "checkpoints/pusht/$($model)_fp16.pt" --cost $cost --goal $goal --name $name 2>&1 | ForEach-Object {"$_"} | Tee-Object "results\pusht\logs\plan_$name.log" | Select-String 'seed|rror' | ForEach-Object Line
  if($LASTEXITCODE -ne 0){ "FAILED $name (exit $LASTEXITCODE), no result"; exit 1 } }
function Get-Rate($name){ $j=Get-Content "results\pusht\planning\$name.json" -Raw | ConvertFrom-Json; $q=$j.seeds.PSObject.Properties | ForEach-Object { $_.Value } | ForEach-Object { [int]$_.success }; ($q | Measure-Object -Average).Average }
foreach($c in 'geometry','both','content'){ Test-Plan $Tag $c 25 "$($Tag)_$c" }
$g=Get-Rate "$($Tag)_geometry"; $b=Get-Rate "$($Tag)_both"; "standard test: geometry $g, geometry + content $b"
if($g -ge 0.9 -and $b -ge 0.9){
  if(-not (Test-Path results\pusht\planning\head_alone_goal50.json)){ Test-Plan 'geo_lab128' 'head' 50 'head_alone_goal50' }
  foreach($c in 'geometry','both','content'){ Test-Plan $Tag $c 50 "$($Tag)_$($c)_goal50" } } else { 'not both near 100 %: goals twice as far skipped' }
"DONE $Tag"