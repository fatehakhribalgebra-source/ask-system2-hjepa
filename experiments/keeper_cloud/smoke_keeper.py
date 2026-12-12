"""Crash test of the Keeper wiring (screens, place graph, takeover with level 3 skipped, save/resume) with any
H-JEPA checkpoint. Thresholds are opened up so the takeover path runs; results mean nothing with an untrained model.

  python experiments/keeper_cloud/smoke_keeper.py --ckpt data/ckpts/ant/ant_hjepa_l3/random/ant_hjepa_l3_object.ckpt
"""
import argparse, json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from system2.friston_games.keeper import KeeperWalker, load_head  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default=None)
ap.add_argument('--budget', type=int, default=20)
ap.add_argument('--out', default=str(ROOT / 'results' / 'keeper_cloud' / 'smoke'))
a = ap.parse_args()
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
w = KeeperWalker(budget=a.budget, ckpt=a.ckpt, head=load_head(ROOT / 'checkpoints/tmaze_colour/fast_l3_D384_lam30.pt', torch),
                 K0=4, n_min=0, p_min=0.0, q_min=0.0, frame_every=2)
print('built', round(time.time() - t0, 1), flush=True)
print('G1', json.dumps(w.check_screens(8)), flush=True)
w.place_at(0)
print('arrival read', w.sense_arrival(2, 1), 'feedback read', w.sense_feedback(1), w.sense_feedback(2), flush=True)
for dst in (2, 0, 1, 0):
    print('walk', w.place, '->', dst, '=>', w.walk(w.place, dst), w.log[-1]['legs'], round(time.time() - t0, 1), flush=True)
g = w.refit()
print('refit K', g.K, 'succ', g.succ.sum(), 'fail', g.fail.sum(), flush=True)
# the untrained model puts every frame in one place, so force a 3-place route to run the takeover path
import numpy as np  # noqa: E402
def forced(dst, k):
    s = int(g.posterior(w.latent(w.world.infos['pixels'][0, -1], w._state())).argmax())
    return [s, (s + 1) % g.K, (s + 2) % g.K], 'forced'
w.takeover_route = forced
for dst in (2, 0):
    print('walk', w.place, '->', dst, '=>', w.walk(w.place, dst), w.log[-1]['legs'], round(time.time() - t0, 1), flush=True)
w.save_state(out)
w2_legs = len(w.legs)
w.load_state(out)
assert len(w.legs) == w2_legs
print('planners', [l['planner'] for l in w.legs], 'done', round(time.time() - t0, 1), flush=True)
w.close()
