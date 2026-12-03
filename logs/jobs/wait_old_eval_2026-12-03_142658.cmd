@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=wait_old_eval"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: pwsh -NoProfile -Command Wait-Process -Id 15368 -ErrorAction SilentlyContinue 1>>"C:\hjepa\logs\wait_old_eval_2026-12-03_142658.out.log"
pwsh -NoProfile -Command Wait-Process -Id 15368 -ErrorAction SilentlyContinue 1>>"C:\hjepa\logs\wait_old_eval_2026-12-03_142658.out.log" 2>>"C:\hjepa\logs\wait_old_eval_2026-12-03_142658.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\wait_old_eval_2026-12-03_142658.out.log"
