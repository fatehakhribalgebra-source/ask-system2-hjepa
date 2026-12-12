#!/bin/bash
# PointMaze three-ball dev game (seed 22) with colour screens and takeover; resumable, restarts itself up to 20 times.
cd "$(dirname "$0")/../.."
source /home/claude/venv311/bin/activate
export MUJOCO_GL=egl OMP_NUM_THREADS=4 KEEPER_THREADS=4 TS_MUJOCO3=1 HJEPA_REPO=$PWD
OUT=${OUT:-results/keeper/pm_threeball_dev}; mkdir -p $OUT   # OUT=... TAKEOVER= (empty) S1=l1 for other games
for i in $(seq 1 20); do
  if [ -f $OUT/trials.json ]; then O=${OUT}_r$i; R="--resume-from $OUT/trials.json"; else O=$OUT; R=""; fi
  python -m experiments.friston_games.play_on_ant --world pointmaze --game threeball --game-seed 22 --trials 40 \
    --after-commit 3 --screens ${TAKEOVER---takeover} --s1 ${S1:-l2l1} --out $O $R "$@" >> $OUT/run.log 2>&1
  ok=$?
  if [ "$O" != "$OUT" ] && [ -f $O/trials.json ]; then cp $O/* $OUT/ && rm -rf $O; fi
  [ $ok -eq 0 ] && { touch $OUT/DONE; exit 0; }
done
