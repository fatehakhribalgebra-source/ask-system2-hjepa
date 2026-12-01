"""Train a Slow SVReg world model on the kitchen frames, with the paper's map checks on held-out episodes.

  python experiments/kitchen/train_slow_svreg.py --data data/kitchen/train224_k5 --steps 50000 --run cube_cfg
  python experiments/kitchen/train_slow_svreg.py ... --variant svreg     # ablation: no slow channels, plain predictor

Defaults follow the paper's Cube column (Table 6): D=384, lambda=30, encoder lr 1e-4 (Adam), predictor lr 5e-4
(AdamW), batch 64, 3-frame history, slow channels = last 1/8 with weight 1/lambda, gate c0=0.1, no LR schedule.

Map checks (every --eval-every steps and at the end), on held-out episodes only:
  content  : ridge readouts (fit on half of the held-out episodes, scored on the other half) of arm joints, gripper
             and every object's qpos;
  geometry : jaggedness J (9-step moving average, mean over episodes), cost-to-goal rho (Spearman of latent L2 vs
             state L2 over 20k frame pairs; state = robot qpos + object qpos), participation ratio (eff. dim).
Writes results/kitchen/slow_svreg/<run>/{metrics.jsonl, ckpt.pt, args.json}.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from system2.slow_svreg import (SlowSVReg, cost_to_goal_rho, jaggedness, participation_ratio,  # noqa: E402
                                ridge_r2)

# FrankaKitchen obs (59) = robot qpos 9 | robot qvel 9 | object qpos 21 | object qvel 20  (see readout.py)
FACTORS = {'arm joints': list(range(0, 7)), 'gripper': [7, 8], 'bottom burner': [20, 21], 'top burner': [24, 25],
           'light switch': [26, 27], 'slide cabinet': [28], 'hinge cabinet': [29, 30], 'microwave': [31],
           'kettle pos': [32, 33, 34], 'kettle quat': [35, 36, 37, 38]}
STATE = list(range(0, 9)) + list(range(18, 39))


class Windows(torch.utils.data.Dataset):
    """Windows of hist+1 consecutive model frames from one episode; frames read from the memmap in the worker."""

    def __init__(self, path, starts, act, hist):
        self.path, self.starts, self.act, self.hist = str(path), starts, act, hist
        self.frames = None

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        if self.frames is None:
            self.frames = np.load(self.path, mmap_mode='r')
        s = self.starts[i]
        x = torch.from_numpy(np.ascontiguousarray(self.frames[s:s + self.hist + 1]))
        return x, torch.from_numpy(self.act[s:s + self.hist])


def to_input(x, device):                       # uint8 (B, T, H, W, 3) -> float (B, T, 3, H, W) in [0, 1]
    if x.dtype != torch.uint8:                 # cached V-JEPA tokens (B, T, N, C): pass through
        return x.to(device, non_blocking=True).float()
    return x.to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255)


@torch.no_grad()
def encode_all(model, frames, idx, device, bs=256):
    out = []
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(np.ascontiguousarray(frames[idx[i:i + bs]]))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model.encode(to_input(x[None], device)[0])
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def map_checks(model, frames, meta, held_eps, device):
    ep, obs = meta['ep'], meta['obs']
    idx = np.where(np.isin(ep, held_eps))[0]
    model.eval()
    z = encode_all(model, frames, idx, device)
    model.train()
    e = ep[idx]
    fit = np.isin(e, held_eps[: len(held_eps) // 2])
    r2 = {}
    for name, cols in FACTORS.items():
        Y = obs[idx][:, cols]
        if Y[fit].std() < 1e-4 or Y[~fit].std() < 1e-4:
            continue
        r2[name] = float(np.mean(ridge_r2(z[fit], Y[fit], z[~fit], Y[~fit])))
    J = [jaggedness(z[e == u]) for u in np.unique(e)]
    J = float(np.nanmean(J))
    rho = cost_to_goal_rho(z, obs[idx][:, STATE])
    return {'readout_r2': r2, 'J': J, 'rho': rho, 'eff_dim': participation_ratio(z), 'n_frames': int(len(idx))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'data' / 'kitchen' / 'train224_k5'))
    ap.add_argument('--run', default='slow_svreg_cube_cfg')
    ap.add_argument('--variant', choices=['slow_svreg', 'svreg'], default='slow_svreg')
    ap.add_argument('--encoder', choices=['resnet', 'vit_tiny', 'vjepa_lora', 'vjepa_frozen'], default='vit_tiny',
                    help='vjepa_lora = V-JEPA 2.1 ViT-L, frozen blocks <k from the token cache, LoRA on blocks >=k '
                         '(--lora-rank 0: full fine-tune of blocks >=k from the pretrained weights); '
                         'vjepa_frozen = whole V-JEPA frozen, only a head on its cached pooled output (paper two-stage)')
    ap.add_argument('--vjepa-k', type=int, default=16)
    ap.add_argument('--lora-rank', type=int, default=16, help='0 = train the upper blocks fully')
    ap.add_argument('--grid', type=int, default=2, help='token pooling grid for vjepa_lora (1 = mean pool)')
    ap.add_argument('--feat-suffix', default='', help="vjepa_frozen: read vjepa21L_top_g{grid}{suffix}.npy "
                                                       "(e.g. _ema05 = causal EMA over each episode, cache_feature_ema.py)")
    ap.add_argument('--init-ckpt', default=None, help='H-JEPA *_object.ckpt to initialise the ViT-tiny from')
    ap.add_argument('--floor', default='sliced',
                    help='sliced = paper SVReg (random directions); spectral = floor on every covariance eigen-direction; '
                         'topM (e.g. top16) = floor on the M largest eigen-directions only')
    ap.add_argument('--steps', type=int, default=50000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--hist', type=int, default=3)
    ap.add_argument('--D', type=int, default=384)
    ap.add_argument('--lam', type=float, default=30.0)
    ap.add_argument('--beta', type=float, default=None, help='slow-channel weight; default 1/lam (Table 6)')
    ap.add_argument('--c0', type=float, default=0.1)
    ap.add_argument('--lr-enc', type=float, default=1e-4)
    ap.add_argument('--lr-pred', type=float, default=5e-4)
    ap.add_argument('--lr-trunk', type=float, default=None,
                    help='lr for pretrained V-JEPA blocks under full fine-tune (--lora-rank 0); default --lr-enc. '
                         'Paper two-stage used 1e-6..1e-5 for the trunk')
    ap.add_argument('--held-frac', type=float, default=0.25)
    ap.add_argument('--eval-every', type=int, default=5000)
    ap.add_argument('--log-every', type=int, default=200)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = 'cuda'
    data = pathlib.Path(a.data)
    meta = dict(np.load(data / 'meta.npz'))
    src = data / {'vjepa_lora': f'vjepa21L_lower{a.vjepa_k}.npy',
                  'vjepa_frozen': f'vjepa21L_top_g{a.grid}{a.feat_suffix}.npy'}.get(a.encoder, 'frames.npy')
    frames = np.load(src, mmap_mode='r')
    ep = meta['ep']

    eps = np.unique(ep)
    rng = np.random.default_rng(a.seed); rng.shuffle(eps)
    held = np.sort(eps[: int(len(eps) * a.held_frac)])
    train_mask = ~np.isin(ep, held)
    H = a.hist
    s = np.arange(len(ep) - H)
    s = s[(ep[s] == ep[s + H]) & train_mask[s]]                   # windows inside one training episode

    act = meta['act']
    mu, sd = act[train_mask].mean(0), act[train_mask].std(0) + 1e-6
    act = ((act - mu) / sd).astype(np.float32)

    out = ROOT / 'results' / 'kitchen' / 'slow_svreg' / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(a), indent=2))
    print(f'{len(eps)} episodes ({len(held)} held out), {len(s)} training windows, frames {frames.shape}', flush=True)

    slow = a.variant == 'slow_svreg'
    model = SlowSVReg(act.shape[1], D=a.D, hist=H, lam=a.lam, beta=(a.beta if slow else 0.0),
                      c0=a.c0, gated=slow, encoder=a.encoder, init_ckpt=a.init_ckpt, floor=a.floor,
                      vjepa_k=a.vjepa_k, lora_rank=a.lora_rank, grid=a.grid).to(device)
    full_ft = a.encoder == 'vjepa_lora' and a.lora_rank == 0   # pretrained V-JEPA blocks themselves are trained
    trunk = [p for n, p in model.enc.named_parameters()
             if full_ft and p.requires_grad and n.startswith(('blocks.', 'norm.'))]
    ids = {id(p) for p in trunk}
    rest = [p for p in model.enc.parameters() if p.requires_grad and id(p) not in ids]
    groups = [{'params': rest, 'lr': a.lr_enc}] + ([{'params': trunk, 'lr': a.lr_trunk or a.lr_enc}] if trunk else [])
    opt_e = torch.optim.Adam(groups)
    opt_p = torch.optim.AdamW(model.pred.parameters(), lr=a.lr_pred)
    print(f'params: encoder {sum(p.numel() for p in model.enc.parameters())/1e6:.1f}M '
          f'({sum(p.numel() for p in model.enc.parameters() if p.requires_grad)/1e6:.1f}M trainable), '
          f'predictor {sum(p.numel() for p in model.pred.parameters())/1e6:.1f}M, beta {model.beta:.4f}', flush=True)

    ds = Windows(src, s, act, H)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=a.steps * a.batch)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                                     pin_memory=True, persistent_workers=a.workers > 0, drop_last=True)
    log = open(out / 'metrics.jsonl', 'a')
    t0, step, run = time.time(), 0, {}
    for x, u in dl:
        x, u = to_input(x, device), u.to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, parts = model.loss(x, u)
        opt_e.zero_grad(set_to_none=True); opt_p.zero_grad(set_to_none=True)
        loss.backward()
        opt_e.step(); opt_p.step()
        step += 1
        for k_, v in parts.items():
            run[k_] = run.get(k_, 0.0) + v
        if step % a.log_every == 0:
            row = {'step': step, **{k_: v / a.log_every for k_, v in run.items()}, 'sec': round(time.time() - t0)}
            print(json.dumps(row), flush=True); log.write(json.dumps(row) + '\n'); log.flush(); run = {}
        if step % a.eval_every == 0 or step == a.steps:
            m = {'step': step, 'eval': map_checks(model, frames, meta, held, device)}
            print(json.dumps(m), flush=True); log.write(json.dumps(m) + '\n'); log.flush()
            torch.save({'model': model.state_dict(), 'act_mu': mu, 'act_sd': sd, 'held_eps': held, 'args': vars(a),
                        'step': step}, out / 'ckpt.pt')
    print(f'done in {(time.time() - t0) / 60:.1f} min -> {out}', flush=True)


if __name__ == '__main__':
    main()
