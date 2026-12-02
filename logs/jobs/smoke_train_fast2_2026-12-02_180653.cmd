@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=smoke_train_fast2"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/pointmaze_ts/train_levels.py --level fast --max-minutes 1.5 --tag _smoke 1>>"C:\hjepa\logs\smoke_train_fast2_2026-12-02_180653.out.log"
python experiments/pointmaze_ts/train_levels.py --level fast --max-minutes 1.5 --tag _smoke 1>>"C:\hjepa\logs\smoke_train_fast2_2026-12-02_180653.out.log" 2>>"C:\hjepa\logs\smoke_train_fast2_2026-12-02_180653.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\smoke_train_fast2_2026-12-02_180653.out.log"
