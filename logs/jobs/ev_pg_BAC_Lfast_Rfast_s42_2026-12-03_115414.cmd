@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=ev_pg_BAC_Lfast_Rfast_s42"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/pointmaze_ts/eval_s2.py --s2 pg_BAC --seed 42 --n-evals 50 --budget 60 --map-level fast_K1_D384_lam30 --reflex-level fast_K1_D384_lam30 1>>"C:\hjepa\logs\ev_pg_BAC_Lfast_Rfast_s42_2026-12-03_115414.out.log"
python experiments/pointmaze_ts/eval_s2.py --s2 pg_BAC --seed 42 --n-evals 50 --budget 60 --map-level fast_K1_D384_lam30 --reflex-level fast_K1_D384_lam30 1>>"C:\hjepa\logs\ev_pg_BAC_Lfast_Rfast_s42_2026-12-03_115414.out.log" 2>>"C:\hjepa\logs\ev_pg_BAC_Lfast_Rfast_s42_2026-12-03_115414.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\ev_pg_BAC_Lfast_Rfast_s42_2026-12-03_115414.out.log"
