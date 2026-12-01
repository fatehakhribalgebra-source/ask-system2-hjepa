"""Two-level check: plain-SVReg head (level 1, fast) + Slow SVReg head (level 2, slow), latents side by side.

  python experiments/kitchen/concat_levels.py
Both heads sit on frozen V-JEPA + causal EMA features (top64 floor). Map checks (same held-out split) on: level 1
alone, level 2 alone, and [level 1, level 2] (768). If the pair keeps the gripper of level 1 and the light / kettle
of level 2, splitting fast and slow factors across two levels is worth building (H-JEPA / pyramid, 1 Dec idea).
Writes results/kitchen/concat_levels.json.
"""
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments' / 'kitchen'))
from system2.slow_svreg import SlowSVReg  # noqa: E402
from train_slow_svreg import map_checks  # noqa: E402

RUNS = {'level 1: SVReg': 'vjf_ema05_top64_D384_l1', 'level 2: Slow SVReg': 'vjf_ema05_slow_top64_D384_l1_b1'}


def load(run, act_dim):
    ck = torch.load(ROOT / 'results/kitchen/slow_svreg' / run / 'ckpt.pt', map_location='cpu', weights_only=False)
    a = ck['args']
    slow = a['variant'] == 'slow_svreg'
    m = SlowSVReg(act_dim, D=a['D'], hist=a['hist'], lam=a['lam'], beta=(a['beta'] if slow else 0.0), c0=a['c0'],
                  gated=slow, encoder=a['encoder'], floor=a['floor'], grid=a.get('grid', 2)).cuda()
    m.load_state_dict(ck['model']); m.eval()
    return m, np.asarray(ck['held_eps'])


class Pair(torch.nn.Module):
    def __init__(self, ms):
        super().__init__(); self.ms = torch.nn.ModuleList(ms)

    def encode(self, x):
        return torch.cat([m.encode(x) for m in self.ms], -1)


def main():
    data = ROOT / 'data' / 'kitchen' / 'train224_k5'
    meta = dict(np.load(data / 'meta.npz'))
    feats = np.load(data / 'vjepa21L_top_g2_ema05.npy', mmap_mode='r')
    models, held = [], None
    for name, run in RUNS.items():
        m, h = load(run, meta['act'].shape[1])
        assert held is None or np.array_equal(h, held), 'runs must share the held-out split'
        held = h; models.append(m)
    out = {}
    for name, m in [*zip(RUNS, models), ('both levels (768)', Pair(models))]:
        out[name] = map_checks(m, feats, meta, held, 'cuda')
        e = out[name]; r = e['readout_r2']
        print(f"{name:22s} J {e['J']:.2f} rho {e['rho']:.2f} eff {e['eff_dim']:.1f} | arm {r['arm joints']:.2f} "
              f"grip {r['gripper']:.2f} light {r['light switch']:.2f} kpos {r['kettle pos']:.2f} "
              f"kquat {r['kettle quat']:.2f} hinge {r['hinge cabinet']:.2f}", flush=True)
    (ROOT / 'results/kitchen/concat_levels.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
