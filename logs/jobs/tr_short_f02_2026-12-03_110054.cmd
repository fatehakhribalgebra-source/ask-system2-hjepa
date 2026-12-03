@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=tr_short_f02"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/pointmaze_ts/train_many.py --max-minutes 10 --eval-every 1000000 --tag short_f02 --floor 0.2 --floor-within 0.1 1>>"C:\hjepa\logs\tr_short_f02_2026-12-03_110054.out.log"
python experiments/pointmaze_ts/train_many.py --max-minutes 10 --eval-every 1000000 --tag short_f02 --floor 0.2 --floor-within 0.1 1>>"C:\hjepa\logs\tr_short_f02_2026-12-03_110054.out.log" 2>>"C:\hjepa\logs\tr_short_f02_2026-12-03_110054.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\tr_short_f02_2026-12-03_110054.out.log"
