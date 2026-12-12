#!/bin/bash
# Keeper dev game on the cloud CPU machine: three-ball, seed 22, screens + takeover. Restarts itself from the saved
# trials.json if the process dies (each trial is saved as soon as it ends).
cd "$(dirname "$0")/../.."
source /home/claude/venv311/bin/activate
export MUJOCO_GL=egl HJEPA_HOME=$PWD/data OMP_NUM_THREADS=${THREADS:-4}
OUT=results/keeper/threeball_dev
mkdir -p $OUT
for i in $(seq 1 20); do
  RES=""
  [ -f $OUT/trials.json ] && RES="--resume-from $OUT/trials.json"
  CHK="--check-screens 100"; [ -f $OUT/g1_screens.json ] && CHK=""
  python experiments/friston_games/play_on_ant.py --game threeball --game-seed 22 --trials 40 --after-commit 3 \
      --screens --takeover $CHK $RES --out $OUT >> $OUT/run.log 2>&1
  code=$?
  echo "exit $code $(date -u +%FT%TZ)" >> $OUT/run.log
  [ $code -eq 0 ] && { echo DONE > $OUT/DONE; break; }
done
