@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=ktv_pg_BAC_A3_far03_ho_last_newdev"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/kitchen/eval_goals.py --agent pg_BAC --lookahead 3 --steer far03_ho_last --split newdev --holdout 1>>"C:\hjepa\logs\ktv_pg_BAC_A3_far03_ho_last_newdev_2026-12-03_172513.out.log"
python experiments/kitchen/eval_goals.py --agent pg_BAC --lookahead 3 --steer far03_ho_last --split newdev --holdout 1>>"C:\hjepa\logs\ktv_pg_BAC_A3_far03_ho_last_newdev_2026-12-03_172513.out.log" 2>>"C:\hjepa\logs\ktv_pg_BAC_A3_far03_ho_last_newdev_2026-12-03_172513.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\ktv_pg_BAC_A3_far03_ho_last_newdev_2026-12-03_172513.out.log"
