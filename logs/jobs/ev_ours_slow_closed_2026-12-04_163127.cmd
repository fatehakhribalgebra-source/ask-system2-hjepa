@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=ev_ours_slow_closed"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/pointmaze_ts/eval_s2.py --s2 mpc --seed 42 --n-evals 50 --budget 60 --wm long_f05 --slow slow_K4_w0.5 --maze closed 1>>"C:\hjepa\logs\ev_ours_slow_closed_2026-12-04_163127.out.log"
python experiments/pointmaze_ts/eval_s2.py --s2 mpc --seed 42 --n-evals 50 --budget 60 --wm long_f05 --slow slow_K4_w0.5 --maze closed 1>>"C:\hjepa\logs\ev_ours_slow_closed_2026-12-04_163127.out.log" 2>>"C:\hjepa\logs\ev_ours_slow_closed_2026-12-04_163127.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\ev_ours_slow_closed_2026-12-04_163127.out.log"
