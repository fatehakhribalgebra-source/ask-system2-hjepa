"""Time H-JEPA's 3-level planner per env step on this machine (12 Dec cloud check).

  python experiments/keeper_cloud/time_cpu.py --ckpt data/ckpts/ant/ant_hjepa_l3/random/ant_hjepa_l3_object.ckpt --steps 12

With the untrained same-architecture checkpoint the plans are meaningless; only the seconds per step count.
"""
import argparse, json, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from system2.friston_games.ant_walker import AntWalker  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default=None); ap.add_argument('--steps', type=int, default=12)
ap.add_argument('--threads', type=int, default=0); ap.add_argument('--budget', type=int, default=0); ap.add_argument('--out', default=None)
a = ap.parse_args()
import torch
if a.threads: torch.set_num_threads(a.threads)
t0 = time.time()
w = AntWalker(seed=42, budget=a.budget or a.steps, ckpt=a.ckpt, n_exemplars=2)
t_build = time.time() - t0
w.place_at(0)
lvl_t = {}
for lv, sol in w.solver.level_solvers.items():           # seconds spent in each level's GD solve
    def wrap(f, lv=lv):
        def g(*x, **k):
            s0 = time.time(); r = f(*x, **k); lvl_t.setdefault(lv, []).append(round(time.time() - s0, 2)); return r
        return g
    sol.solve = wrap(sol.solve)
times = []
ex = w.ex[2][0]
goal_step = {'goal': np.asarray(ex['pixels'])[None, None], 'goal_proprio': w._proprio(ex)[None, None],
             'goal_xy': np.asarray(ex['xy'], np.float32)[None, None]}
w._find('set_navigation_goal')(goal_xy=w.xy[2]); w.policy.reset(); w.policy.eval_budget = a.budget or a.steps
from copy import deepcopy
with torch.enable_grad():
    for i in range(a.steps):
        w.world.infos.update(deepcopy(goal_step))
        w.world.envs.unwrapped._autoreset_envs = np.zeros((1,))
        s = time.time(); w.world.step(); times.append(time.time() - s)
        print(f'step {i+1}: {times[-1]:.2f} s', flush=True)
t = np.array(times)
res = dict(build_s=round(t_build, 1), threads=torch.get_num_threads(), steps=len(t), per_step_s=t.round(2).tolist(),
           mean_s=round(float(t.mean()), 2), median_s=round(float(np.median(t)), 2), level_solve_s={str(k): v for k, v in lvl_t.items()})
print(json.dumps(res))
if a.out: pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
w.close()
