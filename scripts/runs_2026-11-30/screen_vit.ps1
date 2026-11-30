# 30 Nov: 8k-step screen of ViT-tiny Slow SVReg on the kitchen, one run after another (logs in logs/).
# Run from the repo root:  powershell -File scripts/runs_2026-11-30/screen_vit.ps1
$PY = "$env:LOCALAPPDATA\miniconda3\envs\hjepa\python.exe"
$env:PYTHONUTF8 = "1"; $env:PYTHONWARNINGS = "ignore"
$cube = "data/ckpts/cube/cube_hjepa_l2/seed42/cube_hjepa_l2_object.ckpt"
$common = @('experiments/kitchen/train_slow_svreg.py', '--encoder', 'vit_tiny', '--steps', '8000', '--eval-every', '2000', '--lr-enc', '5e-5')
$runs = @(
  @{ name = 'vit_cube_sliced384';      extra = @('--init-ckpt', $cube, '--floor', 'sliced',   '--D', '384') },
  @{ name = 'vit_cube_spectral128';    extra = @('--init-ckpt', $cube, '--floor', 'spectral', '--D', '128') },
  @{ name = 'vit_scratch_spectral128'; extra = @('--floor', 'spectral', '--D', '128', '--lr-enc', '1e-4') }
)
foreach ($r in $runs) {
  & $PY @common @($r.extra) --run $r.name *> "logs/kitchen_screen_$($r.name).log"
}
