#!/bin/bash
# PointMaze three-ball, 4-place architecture (edge actions, latent arrival, level 1, white = correct); resumable.
cd "$(dirname "$0")/../.."
source /home/claude/venv311/bin/activate
export MUJOCO_GL=egl OMP_NUM_THREADS=4 KEEPER_THREADS=4 TS_MUJOCO3=1 HJEPA_REPO=$PWD
OUT=${OUT:-results/keeper/pm4_threeball}; mkdir -p $OUT
for i in $(seq 1 20); do
  if [ -f $OUT/trials.json ]; then O=${OUT}_r$i; R="--resume-from $OUT/trials.json"; else O=$OUT; R="--check-screens 150"; fi
  python -m experiments.friston_games.play_on_ant --world pointmaze4 --game threeball --game-seed 22 --trials 40 \
    --after-commit 3 --screens --fb-colour white --n-none 100 --out $O $R "$@" >> $OUT/run.log 2>&1
  ok=$?
  if [ "$O" != "$OUT" ] && [ -f $O/trials.json ]; then cp $O/* $OUT/ && rm -rf $O; fi
  [ $ok -eq 0 ] && { touch $OUT/DONE; exit 0; }
done
