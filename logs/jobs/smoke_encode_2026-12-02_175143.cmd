@echo off
set "HJEPA_HOME=C:\hjepa\data"
set "HOME=C:\Users\TP130289"
set "USERPROFILE=C:\Users\TP130289"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "HJEPA_SAFE_JOB=smoke_encode"
set "PATH=C:\Users\TP130289\Tools\miniforge3\envs\hjepa;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Library\bin;C:\Users\TP130289\Tools\miniforge3\envs\hjepa\Scripts;C:\Users\TP130289\Tools\Git\cmd;C:\Users\TP130289\Tools\gh\bin;C:\Program Files\PowerShell\7;%PATH%"

cd /d "C:\hjepa"
echo [%DATE% %TIME%] start: python experiments/pointmaze_ts/encode_split.py --split train --max-episodes 20 --chunk 10 1>>"C:\hjepa\logs\smoke_encode_2026-12-02_175143.out.log"
python experiments/pointmaze_ts/encode_split.py --split train --max-episodes 20 --chunk 10 1>>"C:\hjepa\logs\smoke_encode_2026-12-02_175143.out.log" 2>>"C:\hjepa\logs\smoke_encode_2026-12-02_175143.err.log"
echo [%DATE% %TIME%] exit code %ERRORLEVEL% 1>>"C:\hjepa\logs\smoke_encode_2026-12-02_175143.out.log"
