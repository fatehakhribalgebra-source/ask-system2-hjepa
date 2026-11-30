# V-JEPA 2.1 ViT-L + LoRA (La-JEPA recipe: rank 16, alpha 32, last 8 blocks) trained with Slow SVReg, spectral floor, D=128.
# A: slow weight 1/lambda (Table 6 reading)   B: slow weight 1 (Fig 5 caption reading)
$env:HJEPA_HOME = "$PSScriptRoot\..\..\data"; $env:HOME = $env:USERPROFILE; $env:PYTHONUTF8 = 1
$py = "$env:LOCALAPPDATA\miniconda3\envs\hjepa\python.exe"
Set-Location "$PSScriptRoot\..\.."
foreach ($r in @(@{run='vjepa_lora_spectral128_b033'; beta='0.0333'}, @{run='vjepa_lora_spectral128_b1'; beta='1.0'})) {
    & $py experiments/kitchen/train_slow_svreg.py --encoder vjepa_lora --floor spectral --D 128 --beta $r.beta `
        --steps 8000 --eval-every 2000 --workers 4 --run $r.run *> "logs/kitchen_$($r.run).log"
}
