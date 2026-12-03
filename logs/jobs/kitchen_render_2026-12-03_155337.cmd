@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=kitchen_render"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/kitchen/render_dataset.py --datasets D4RL/kitchen/mixed-v2 --size 224 --workers 4 1>>"C:\hjepa\logs\kitchen_render_2026-12-03_155337.out.log"
python experiments/kitchen/render_dataset.py --datasets D4RL/kitchen/mixed-v2 --size 224 --workers 4 1>>"C:\hjepa\logs\kitchen_render_2026-12-03_155337.out.log" 2>>"C:\hjepa\logs\kitchen_render_2026-12-03_155337.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\kitchen_render_2026-12-03_155337.out.log"
