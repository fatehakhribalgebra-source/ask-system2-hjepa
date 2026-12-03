@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=kwm_vit_ho"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/kitchen/world_model.py --net vit --width 384 --holdout --tag vit_ho --steps 30000 1>>"C:\hjepa\logs\kwm_vit_ho_2026-12-03_183615.out.log"
python experiments/kitchen/world_model.py --net vit --width 384 --holdout --tag vit_ho --steps 30000 1>>"C:\hjepa\logs\kwm_vit_ho_2026-12-03_183615.out.log" 2>>"C:\hjepa\logs\kwm_vit_ho_2026-12-03_183615.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\kwm_vit_ho_2026-12-03_183615.out.log"
