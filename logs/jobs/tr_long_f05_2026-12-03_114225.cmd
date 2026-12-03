@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=tr_long_f05"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/pointmaze_ts/train_many.py --tag long_f05 --steps 100000 --eval-every 5000 --floor 0.5 --floor-within 0.25 --cosine 1>>"C:\hjepa\logs\tr_long_f05_2026-12-03_114225.out.log"
python experiments/pointmaze_ts/train_many.py --tag long_f05 --steps 100000 --eval-every 5000 --floor 0.5 --floor-within 0.25 --cosine 1>>"C:\hjepa\logs\tr_long_f05_2026-12-03_114225.out.log" 2>>"C:\hjepa\logs\tr_long_f05_2026-12-03_114225.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\tr_long_f05_2026-12-03_114225.out.log"
