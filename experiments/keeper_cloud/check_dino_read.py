# Screen-read check (fateh, Dec 14): read the game's screens in raw frozen DINOv2 features instead of the walking latent.
# Same exemplars as the game (5 per place + 100 plain floor views), same G1 test (150 screens at places), plus a harder
# test: 300 plain maze views at random floor poses (where the earlier misreads came from) and 100 colour screens.
# python -m experiments.keeper_cloud.check_dino_read OUT.json
import sys, json, time, numpy as np
from system2.friston_games.pointmaze_walker import FourPlaceWalker
from experiments.pointmaze_ts.many_mazes import sample_start
w = FourPlaceWalker(arm_shift=0.3, kernel_q=0.8, colour_confirm=True, seed=42, cap=60, tol=0.5, log=[], checkpoints=False,
                    opt_steps=30, screens=True, fb_symbol='white', n_none=100, wm=None, level='fast_K1_D384_lam30')
r2 = np.random.default_rng(42 + 1)
floor = [w._info(sample_start(w.walls, r2)[:2], r2.uniform(-1, 1, 2)) for _ in range(100)]   # as in __init__
infos = [i for v in w.ex.values() for i in v]
rt = np.random.default_rng(99)
test_floor = [w._info(sample_start(w.walls, rt)[:2], rt.uniform(-1, 1, 2)) for _ in range(300)]
test_col = [(w.screen.symbols[1 + k % (len(w.screen.symbols) - 1)], w._info(sample_start(w.walls, rt)[:2], rt.uniform(-1, 1, 2))) for k in range(100)]
out = {}
for mode in ('latent', 'dino_cls', 'dino_grid'):
    t0 = time.time(); w.read = mode; w.screen.record(infos, floor)
    g1 = w.check_screens(150)
    fl = [w.screen.read(i['pixels'], i) for i in test_floor]
    plain_ok = sum(g == 'none' for g, _ in fl)
    margin = [min(v for k, v in d.items() if k != 'none') / max(d['none'], 1e-9) for _, d in fl]   # >1: none clearly nearest
    col_ok = sum(w.screen.read(w.screen.frame(s, i['pixels']), i)[0] == s for s, i in test_col)
    out[mode] = dict(g1=g1['acc'], g1_n=150, plain_floor=f'{plain_ok}/300', colour_screens=f'{col_ok}/100',
                     min_margin_plain=round(float(np.min(margin)), 2), dim=int(w.screen.ex['none'].shape[1]),
                     wrong_plain=[g for g, _ in fl if g != 'none'][:10], sec=round(time.time() - t0, 1))
    print(mode, out[mode], flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
