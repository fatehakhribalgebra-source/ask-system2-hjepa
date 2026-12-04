"""Why does the dream from ONE image fail (dream_maps.py 'chain')? (4 Dec 2026)

From every free cell of the 40 unseen mazes, take the same first hop to a truly FREE neighbour (real walls used: this is a diagnosis) and then push to
the 4 sides. Same question after three kinds of hop:
  real   the hop is done in the simulator and the model sees the new image (the hop itself is checked here)
  dream  the hop is only dreamt
  fresh  the dreamt latent is thrown away and replaced by the real image in the middle of the next cell (best case, = 'local')
Reported: where the ball is after the hop (distance to the middle of the next cell), how far the next push moves the ball when the side is free / a
wall, and the share of sides told apart correctly with the best single threshold (chosen on the same data: flattering to all three alike).
python experiments/pointmaze_ts/dream_chain_check.py -> results/pointmaze_ts/dreams/chain_check.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from experiments.pointmaze_ts.dream_maps import DATA, DIRS, HOP, OUT, PUSH, ROOT, Dreamer, inner
from experiments.pointmaze_ts.many_mazes import Sim, patch

te = np.load(DATA / "test.npz"); ti = [i for i, n in enumerate(te["names"]) if str(n).startswith("rand")]
sim, J = Sim(), []
for i in ti:
    w, bg = te["walls"][i], te["bg"][i]; sim.set_maze(w)
    for c in np.argwhere(~w)[::3]:
        n = [c + d for d in DIRS if not w[tuple(c + d)]]
        if not n:
            continue
        n = n[len(J) % len(n)]; s = np.r_[c, 0.0, 0.0].astype(np.float64); a = np.clip(HOP * (n - c), -1, 1); A = np.repeat(np.array([a, a, -a, -a]), 5, 0); e = sim.rollout(s, A)[-1]
        J.append(dict(maze=i, n=n, acts=A.reshape(4, 5, 2), start=(s.astype(np.float32), patch(sim.image(s[:2]), bg)), real=(e.astype(np.float32), patch(sim.image(e[:2]), bg)), fresh=(np.r_[n, 0, 0].astype(np.float32), patch(sim.image(n), bg)),
                      open=[not w[tuple(n + d)] for d in DIRS], use=[inner(n + d) for d in DIRS], truth=[float((sim.rollout(e, np.repeat([PUSH * d], 10, 0))[-1][:2] - e[:2]) @ d) for d in DIRS]))
D = Dreamer(ROOT / "checkpoints" / "ts_many" / "long_f05.pt"); D.fit_reader()
see = lambda k: torch.cat([D.see(te["bg"][j["maze"]], [j[k]]) for j in J]); f = lambda x: torch.as_tensor(np.array(x), device=D.dv).float()
Z = dict(real=see("real"), fresh=see("fresh"), dream=D.roll(see("start"), f([j["acts"] for j in J]))); n, op, use = f([j["n"] for j in J]), np.array([j["open"] for j in J]), np.array([j["use"] for j in J])
res = dict(hops=len(J), simulator=dict(after_hop=round(float(np.median([np.linalg.norm(j["real"][0][:2] - j["n"]) for j in J])), 3), push_free=round(float(np.array([j["truth"] for j in J])[op & use].mean()), 3), push_wall=round(float(np.array([j["truth"] for j in J])[~op & use].mean()), 3)))
d = f(DIRS); acts = (PUSH * d)[:, None, None].expand(-1, 2, 5, -1)
for k, z in Z.items():
    p = D.read(D.vis(z)); mv = torch.stack([((D.read(D.vis(D.roll(z, acts[q][None].expand(len(z), -1, -1, -1)))) - p) * d[q]).sum(-1) for q in range(4)], 1).cpu().numpy(); m, o = mv[use], op[use]; t = np.quantile(m, np.linspace(0, 1, 200))
    res[k] = dict(place_after_hop=round((p - n).norm(dim=1).median().item(), 3), place_wrong=round(((p - n).norm(dim=1) > 0.75).float().mean().item(), 3), push_free=round(float(m[o].mean()), 3), push_wall=round(float(m[~o].mean()), 3), told_apart=round(float(max(((m > x) == o).mean() for x in t)), 3), always_free=round(float(o.mean()), 3))
print("RESULT", json.dumps(res, indent=1)); (OUT / "chain_check.json").write_text(json.dumps(res, indent=1))
