# Copied from experiments/tmaze_colour/train_fast_l3.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""The PointMaze fast level (2 Dec, experiments/pointmaze_ts/train_levels.py --level fast), on the TOP level only:
a fast head on the frozen z3 of the released ant_hjepa_l3 (seed 42), the model the 8 Dec T-maze games walk with.

  fast level on L3: head g_f (MLP z3 -> 2048 -> D) + gated-residual predictor over ONE level-3 step (20 env steps),
                    loss = pred + lam * SVReg                    (as the PointMaze fast level; no slowness)
Same Level class, optimiser, window (8 steps), lam 30, D 384 as on 2 Dec. 10 % of episodes held out for the map checks
(xy R2, rho, J, PR), reported next to the frozen z3 itself.

  python experiments/tmaze_colour/train_fast_l3.py [--steps 6000]
  -> data/tmaze_colour/fast_l3/ckpt.pt, checkpoints/tmaze_colour/fast_l3_D384_lam30.pt (fp16 head only),
     results/tmaze_colour/fast_l3.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from experiments.pointmaze_ts.train_levels import Level
from ask.system2.safe_runtime import Checkpointer, apply_limits
from ask.worldmodel.slow_svreg import (cost_to_goal_rho, jaggedness, participation_ratio, ridge_r2, slowness,
                                spectral_floor, svreg)


@torch.no_grad()
def map_checks(enc, Z, XY, dev):
    Ztr, Zte = enc(Z[~dev].reshape(-1, Z.shape[-1])), enc(Z[dev].reshape(-1, Z.shape[-1]))
    Str, Ste = XY[~dev].reshape(-1, 2), XY[dev].reshape(-1, 2)
    r2 = ridge_r2(Ztr[:20000], Str[:20000], Zte, Ste)
    Zd = Zte.reshape(dev.sum(), Z.shape[1], -1)
    J = float(np.nanmean([jaggedness(z) for z in Zd])) if Z.shape[1] > 10 else float('nan')
    return dict(r2_xy=round(float(r2.mean()), 3), J=round(J, 3), rho=round(cost_to_goal_rho(Zte, Ste), 3),
                PR=round(participation_ratio(Zte), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'data' / 'tmaze_colour' / 'z3_seqs.npz'))
    ap.add_argument('--D', type=int, default=384)
    ap.add_argument('--lam', type=float, default=30.0)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--floor', default='sliced', help='sliced (SVReg) | topN (std >= 1 on the N largest directions)')
    ap.add_argument('--beta', type=float, default=0.0, help='slowness weight on the last 1/8 dims (Slow SVReg: 1/lam)')
    a = ap.parse_args()
    apply_limits()
    torch.manual_seed(0)
    slow = a.beta > 0
    name = f"{'slow' if slow else 'fast'}_l3_D{a.D}_lam{a.lam:g}" + ('' if a.floor == 'sliced' else f'_{a.floor}')
    d = np.load(a.data)
    Z, A, XY = d['z'].astype(np.float32), d['act'], d['xy']
    rng = np.random.default_rng(0)
    dev_set = rng.choice(len(Z), int(len(Z) * 0.1), replace=False)
    dev = np.zeros(len(Z), bool); dev[dev_set] = True
    T = Z.shape[1]
    print(f'[{name}] episodes {len(Z)} (dev {dev.sum()}), seq {T}, z3 {Z.shape[-1]}, act {A.shape[-1]}', flush=True)
    dv = torch.device('cuda')
    win = min(T, 8)
    model = Level(A.shape[-1], D=a.D, hist=win, lam=a.lam, beta=a.beta, in_dim=Z.shape[-1]).to(dv)

    def loss_fn(x, act):                                     # Level.loss with the chosen floor
        z = model.head(x)
        pred = (model.pred(z[:, :-1], act) - z[:, 1:]).pow(2).sum(-1).mean()
        zf = z.reshape(-1, a.D)
        reg = svreg(zf) if a.floor == 'sliced' else spectral_floor(zf, top=int(a.floor[3:]))
        sl = slowness(z[..., -model.k_slow:]) if slow else z.new_zeros(())
        return pred + a.lam * reg + a.beta * sl, dict(pred=pred.item(), floor=reg.item(), slow=sl.item())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    ck = Checkpointer(ROOT / 'data' / 'tmaze_colour' / name / 'ckpt.pt', every_min=15)
    st = ck.load()
    step = 0
    if st:
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); step = st['step']
    tr = np.flatnonzero(~dev)
    Zt, At = torch.as_tensor(Z[tr], device=dv), torch.as_tensor(A[tr], device=dv)
    t0, hist = time.time(), []
    while step < a.steps:
        b = torch.randint(0, len(tr), (a.batch,), device=dv)
        s0 = torch.randint(0, T - win + 1, (1,)).item()
        loss, parts = loss_fn(Zt[b, s0:s0 + win], At[b, s0:s0 + win - 1])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1
        if step % 200 == 0:
            hist.append(dict(step=step, loss=round(loss.item(), 4), **{k: round(v, 4) for k, v in parts.items()}))
            print(f'  step {step} {hist[-1]} {time.time() - t0:.0f}s', flush=True)
        ck.maybe_save(lambda: dict(model=model.state_dict(), opt=opt.state_dict(), step=step, args=vars(a)))
    ck.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, args=vars(a)))
    model.eval()
    enc = lambda X: model.encode(torch.as_tensor(X, device=dv)).cpu().numpy()
    checks = map_checks(enc, Z, XY, dev)
    ref = map_checks(lambda X: np.asarray(X), Z, XY, dev)
    out = ROOT / 'checkpoints' / 'tmaze_colour'; out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(head={k: v.half() for k, v in model.head.state_dict().items()}, in_dim=Z.shape[-1], D=a.D,
                    args=vars(a)), out / f'{name}.pt')
    res = dict(name=name, steps=step, checks=checks, frozen_z3=ref, history=hist, wall_s=round(time.time() - t0, 1))
    r = ROOT / 'results' / 'tmaze_colour'; r.mkdir(parents=True, exist_ok=True)
    (r / f'{name}.json').write_text(json.dumps(res, indent=1))
    print('RESULT', name, checks, 'frozen z3:', ref, flush=True)


if __name__ == '__main__':
    main()
