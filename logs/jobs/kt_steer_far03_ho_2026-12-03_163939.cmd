@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=kt_steer_far03_ho"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/kitchen/steer.py --tag far03_ho --hmax 0 --steps 20000 --noise 0.3 --drop 0.2 --holdout 1>>"C:\hjepa\logs\kt_steer_far03_ho_2026-12-03_163939.out.log"
python experiments/kitchen/steer.py --tag far03_ho --hmax 0 --steps 20000 --noise 0.3 --drop 0.2 --holdout 1>>"C:\hjepa\logs\kt_steer_far03_ho_2026-12-03_163939.out.log" 2>>"C:\hjepa\logs\kt_steer_far03_ho_2026-12-03_163939.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\kt_steer_far03_ho_2026-12-03_163939.out.log"
