@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=klev_K10_top64_lam30_b0.033_s0"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/kitchen/levels.py --K 10 --floor top64 --lam 30 --wm vit_ho 1>>"C:\hjepa\logs\klev_K10_top64_lam30_b0.033_s0_2026-12-04_143527.out.log"
python experiments/kitchen/levels.py --K 10 --floor top64 --lam 30 --wm vit_ho 1>>"C:\hjepa\logs\klev_K10_top64_lam30_b0.033_s0_2026-12-04_143527.out.log" 2>>"C:\hjepa\logs\klev_K10_top64_lam30_b0.033_s0_2026-12-04_143527.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\klev_K10_top64_lam30_b0.033_s0_2026-12-04_143527.out.log"
