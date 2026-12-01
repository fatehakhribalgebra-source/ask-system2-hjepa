"""Fair AntMaze comparison (1 Dec 2026): RGM with a map counted from the TRAIN split only vs H-JEPA's own planner (gd).

50 tasks x seeds 42/43/44 x 3 seeded start poses (--deterministic --repeat R), paired: the same seed + pose for both
planners. Maps: data/rgm_paper_z3_k64_train_seed{S}.pkl (scripts/runs_2026-12-01/build_train_split_maps.sh).
Run with:  python experiments/run_queue.py scripts/runs_2026-12-01/queue_fair_antmaze.py --parallel 3
"""
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
PY = os.path.join(os.environ['LOCALAPPDATA'], 'miniconda3', 'envs', 'hjepa', 'python.exe')
EVAL = 'experiments/antmaze/eval_l3_planner.py'
OUT = 'results/antmaze/train_split_map/paired_50x3'
TASKS = [str(t) for t in range(50)]

JOBS = []
for rep in (0, 1, 2):                      # rep 0 for every seed first, so paired numbers arrive early
    for seed in (42, 43, 44):
        for pl in ('rgm_paper', 'gd'):
            extra = (['--rgm-obs-level', '3', '--rgm-paper-path', f'data/rgm_paper_z3_k64_train_seed{seed}.pkl']
                     if pl == 'rgm_paper' else [])
            JOBS.append(dict(name=f'fair_{pl}_s{seed}_rep{rep}',
                             cmd=[PY, EVAL, '--planner', pl, '--seed', str(seed), '--tasks', *TASKS,
                                  '--deterministic', '--repeat', str(rep),
                                  '--out', f'{OUT}/{pl}/seed{seed}/rep{rep}', *extra]))
