@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=q_klev"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: pwsh -NoProfile -File scripts/runs_2026-12-04/queue_after.ps1 -After results/kitchen/world_model/wm_vit_ho.json -Jobs scripts/runs_2026-12-04/jobs_kitchen_levels.txt 1>>"C:\hjepa\logs\q_klev_2026-12-04_141925.out.log"
pwsh -NoProfile -File scripts/runs_2026-12-04/queue_after.ps1 -After results/kitchen/world_model/wm_vit_ho.json -Jobs scripts/runs_2026-12-04/jobs_kitchen_levels.txt 1>>"C:\hjepa\logs\q_klev_2026-12-04_141925.out.log" 2>>"C:\hjepa\logs\q_klev_2026-12-04_141925.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\q_klev_2026-12-04_141925.out.log"
