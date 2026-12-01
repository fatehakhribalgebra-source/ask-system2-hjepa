#!/bin/bash
# Fair AntMaze comparison: RGM maps counted from the TRAIN split only (1 Dec 2026).
# 1,250 episodes (same count as the old val-split map), every 20th of the 25,000 train episodes.
set -e
D="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$LOCALAPPDATA/miniconda3/envs/hjepa/python.exe"
export HJEPA_HOME="$D/data" PYTHONUTF8=1 HOME="$USERPROFILE"
cd "$D"
for S in 42 43 44; do
  "$PY" experiments/antmaze/build/build_latent_seqs.py \
    --data data/datasets/visual_antmaze_medium_explore_stitch_train.h5 \
    --ckpt data/ckpts/ant/ant_hjepa_l3/seed$S/ant_hjepa_l3_object.ckpt \
    --episodes 1250 --every-ep 20 --out data/latent_seqs_ant_train_seed$S.npz || true
  test -f data/latent_seqs_ant_train_seed$S.npz
  "$PY" experiments/antmaze/build/build_rgm_paper.py --level 3 --k 64 \
    --seqs data/latent_seqs_ant_train_seed$S.npz --out data/rgm_paper_z3_k64_train_seed$S.pkl
  echo "== seed $S done $(date)"
done
