# Launch temporal-straightening's plan.py on the released PointMaze-medium checkpoint, through run_safe.ps1.
#   pwsh -File experiments/pointmaze_ts/launch_plan.ps1 -Config plan_gd -Seed 100 -NEvals 50
param(
    [ValidateSet('plan_gd', 'plan_gd_mpc', 'plan_cem')] [string]$Config = 'plan_gd',
    [int]$Seed = 100,
    [int]$NEvals = 50,
    [string]$Model = 'medium_cos1e-1_projglobal_dim384_hw1_sgTrue_lr1e-6',
    [string]$Tag = '',
    [int]$PlotSamples = 2,
    [string[]]$Extra = @()
)
$name = "ts_${Config}_s${Seed}_n${NEvals}$Tag"
$out = "C:/hjepa/results/pointmaze_ts/$name"
$args_ = @("plan.py", "--config-name", "$Config.yaml", "ckpt_base_path=C:/hjepa/data/ts_ckpts", "model_name=$Model",
    "seed=$Seed", "n_evals=$NEvals", "n_plot_samples=$PlotSamples", "decode_for_viz=false", "+wandb_logging=false", "hydra.run.dir=$out") + $Extra
& C:\hjepa\scripts\runs_2026-12-02\run_safe.ps1 -Name $name -Cwd C:\hjepa\third_party\temporal-straightening `
    -SetEnv 'TS_STATES_ONLY=1', 'TS_DATA_PATH=C:\hjepa\data\ts_data\point_maze_medium_states' python @args_
