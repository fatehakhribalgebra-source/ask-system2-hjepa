# Scene-ball read check (Dec 15): which exemplars let raw DINOv2 CLS read a ball drawn at the place, with the agent on top.
import numpy as np, json
from system2.friston_games.pointmaze_walker import FourPlaceWalker
from experiments.pointmaze_ts.many_mazes import sample_start
w = FourPlaceWalker(arm_shift=0.3, kernel_q=0.8, colour_confirm=True, seed=42, cap=60, tol=0.5, log=[], checkpoints=False,
                    opt_steps=30, screens=True, fb_symbol='white', n_none=100, wm=None, level='fast_K1_D384_lam30', read='dino_cls', screen_mode='scene')
syms = ('red', 'green', 'blue', 'white'); ball = [1, 2, 3]
rng = np.random.default_rng(3)
test = [(k, w.xy[k] + rng.uniform(-0.5, 0.5, 2)) for k in ball for _ in range(15)]
def run(tag, infos):
    r2 = np.random.default_rng(43); floor = [w._info(sample_start(w.walls, r2)[:2], r2.uniform(-1, 1, 2)) for _ in range(100)]
    w.screen.record(infos, floor)
    per = {k: [0, 0] for k in ball}; conf = {s: {} for s in syms}
    for k, p in test:
        info = w._info(p)
        for s in syms:
            got, _ = w.screen.read(w.screen.frame(s, info['pixels'], p), info)
            conf[s][got] = conf[s].get(got, 0) + 1; per[k][0] += got == s; per[k][1] += 1
    print(tag, 'per place', per, json.dumps(conf), flush=True)
run('5 per place +-0.15', [i for v in w.ex.values() for i in v])
r = np.random.default_rng(11)
spread = [w._info(w.xy[k] + r.uniform(-0.5, 0.5, 2)) for k in range(4) for _ in range(25)]
run('25 per place +-0.5', spread)
