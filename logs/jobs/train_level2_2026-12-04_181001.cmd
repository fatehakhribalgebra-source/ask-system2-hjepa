@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=train_level2"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python -u experiments/pointmaze_ts/train_level2.py 1>>"C:\hjepa\logs\train_level2_2026-12-04_181001.out.log"
python -u experiments/pointmaze_ts/train_level2.py 1>>"C:\hjepa\logs\train_level2_2026-12-04_181001.out.log" 2>>"C:\hjepa\logs\train_level2_2026-12-04_181001.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\train_level2_2026-12-04_181001.out.log"
