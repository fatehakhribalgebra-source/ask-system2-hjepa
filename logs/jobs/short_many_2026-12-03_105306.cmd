@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=short_many"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python scripts/runs_2026-12-03/paused_runs.py scripts/runs_2026-12-03/short_runs.txt 1>>"C:\hjepa\logs\short_many_2026-12-03_105306.out.log"
python scripts/runs_2026-12-03/paused_runs.py scripts/runs_2026-12-03/short_runs.txt 1>>"C:\hjepa\logs\short_many_2026-12-03_105306.out.log" 2>>"C:\hjepa\logs\short_many_2026-12-03_105306.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\short_many_2026-12-03_105306.out.log"
