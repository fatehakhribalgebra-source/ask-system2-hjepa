@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=q_dev_ladder2"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/runs_2026-12-02/run_queue.ps1 -Jobs scripts/runs_2026-12-02/jobs_dev_ladder.txt -Parallel 2 1>>"C:\hjepa\logs\q_dev_ladder2_2026-12-02_183324.out.log"
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/runs_2026-12-02/run_queue.ps1 -Jobs scripts/runs_2026-12-02/jobs_dev_ladder.txt -Parallel 2 1>>"C:\hjepa\logs\q_dev_ladder2_2026-12-02_183324.out.log" 2>>"C:\hjepa\logs\q_dev_ladder2_2026-12-02_183324.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\q_dev_ladder2_2026-12-02_183324.out.log"
