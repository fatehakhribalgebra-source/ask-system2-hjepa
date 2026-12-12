#!/bin/bash
# PointMaze three-ball dev game (seed 22) with colour screens and takeover; resumable, restarts itself up to 20 times.
cd "$(dirname "$0")/../.."
source /home/claude/venv311/bin/activate
export MUJOCO_GL=egl OMP_NUM_THREADS=4
OUT=results/keeper/pm_threeball_dev; mkdir -p $OUT
for i in $(seq 1 20); do
  R=""; [ -f $OUT/trials.json ] && R="--resume-from $OUT/trials.json --out ${OUT}_r$i" || R="--out $OUT"
  python -m experiments.friston_games.play_on_ant --world pointmaze --game threeball --game-seed 22 --trials 40 \
    --after-commit 3 --screens --takeover --check-screens 100 $R "$@" >> $OUT/run.log 2>&1 && { touch $OUT/DONE; exit 0; }
  [ -f ${OUT}_r$i/trials.json ] && cp ${OUT}_r$i/* $OUT/
done
