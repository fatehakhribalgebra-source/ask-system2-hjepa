"""Compare the latent maps of Slow SVReg and frozen V-JEPA 2.1 on the kitchen, with the same checks and frames.

Frames: the world-model frames (every 5th env step) of the episodes the Slow SVReg run held out (never trained on).
For every feature set:
  content  : ridge readout R^2 per factor, fit on half of the held-out episodes and scored on the other half;
  geometry : jaggedness J (9-step moving average, mean over episodes; 1 = smooth), cost-to-goal rho (Spearman of
             feature L2 vs state L2 over 20k frame pairs; state = robot qpos + object qpos), eff. dim (participation
             ratio).
Feature sets: Slow SVReg latent (384), V-JEPA 2.1 ViT-L global token mean (1024), V-JEPA 4x4 grid (16,384), and a
pixel floor (16x16 grey thumbnail, 256).

  python experiments/kitchen/compare_maps.py --ckpt results/kitchen/slow_svreg/slow_svreg_cube_cfg_s0/ckpt.pt
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from system2.slow_svreg import SlowSVReg, cost_to_goal_rho, jaggedness, participation_ratio, ridge_r2  # noqa: E402
from experiments.kitchen.train_slow_svreg import FACTORS, STATE, encode_all  # noqa: E402

DATASETS = ['mixed-v2', 'complete-v2']                     # same shard order and episode offsets as build_frames.py


def load_vjepa(vdir):
    keys, mean, grid = [], [], []
    shards = [f for d in DATASETS for f in sorted(pathlib.Path(vdir).glob(f'{d}_w*.npz'))]
    for si, f in enumerate(shards):
        d = np.load(f)
        keys += list(zip((d['ep'] + 100_000 * si).tolist(), d['t'].tolist()))
        mean.append(d['mean'].astype(np.float32))
        grid.append(d['grid'].astype(np.float32).reshape(len(d['mean']), -1))
    return {k: i for i, k in enumerate(keys)}, np.concatenate(mean), np.concatenate(grid)


def checks(X, obs, e, held):
    fit = np.isin(e, held[: len(held) // 2])
    r2 = {}
    for name, cols in FACTORS.items():
        Y = obs[:, cols]
        if Y[fit].std() < 1e-4 or Y[~fit].std() < 1e-4:
            continue
        r2[name] = float(np.mean(ridge_r2(X[fit], Y[fit], X[~fit], Y[~fit])))
    J = float(np.nanmean([jaggedness(X[e == u]) for u in np.unique(e)]))
    return {'readout_r2': r2, 'J': J, 'rho': cost_to_goal_rho(X, obs[:, STATE]), 'eff_dim': participation_ratio(X)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(ROOT / 'results/kitchen/slow_svreg/slow_svreg_cube_cfg_s0/ckpt.pt'))
    ap.add_argument('--data', default=str(ROOT / 'data/kitchen/train224_k5'))
    ap.add_argument('--vjepa', default=str(ROOT / 'data/kitchen/vjepa21L_256_k5'))
    ap.add_argument('--out', default=str(ROOT / 'results/kitchen/compare_maps'))
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    args = ck['args']
    held = np.asarray(ck['held_eps'])
    meta = dict(np.load(pathlib.Path(a.data) / 'meta.npz'))
    frames = np.load(pathlib.Path(a.data) / 'frames.npy', mmap_mode='r')
    idx = np.where(np.isin(meta['ep'], held))[0]
    e, obs = meta['ep'][idx], meta['obs'][idx]
    print(f'{len(held)} held-out episodes, {len(idx)} frames (Slow SVReg step {ck["step"]})', flush=True)

    slow = args['variant'] == 'slow_svreg'
    enc = args.get('encoder', 'resnet')
    model = SlowSVReg(meta['act'].shape[1], D=args['D'], hist=args['hist'], lam=args['lam'],
                      beta=(args['beta'] if slow else 0.0), c0=args['c0'], gated=slow, encoder=enc,
                      floor=args.get('floor', 'sliced'), vjepa_k=args.get('vjepa_k', 16),
                      lora_rank=args.get('lora_rank', 16), grid=args.get('grid', 2)).cuda()
    model.load_state_dict(ck['model']); model.eval()
    d = pathlib.Path(a.data)            # V-JEPA runs encode from the same cached tokens / pooled features they trained on
    src = {'vjepa_lora': d / f'vjepa21L_lower{args.get("vjepa_k", 16)}.npy',
           'vjepa_frozen': d / f'vjepa21L_top_g{args.get("grid", 2)}{args.get("feat_suffix", "")}.npy'}.get(enc)
    inp = np.load(src, mmap_mode='r') if src else frames
    feats = {f'Slow SVReg {enc} ({args["D"]})': encode_all(model, inp, idx, 'cuda')}

    if pathlib.Path(a.vjepa).exists():                       # 30 Nov cache (mean + 4x4 grid), not rebuilt on every PC
        vkey, vmean, vgrid = load_vjepa(a.vjepa)
        vi = np.array([vkey[(int(p), int(q))] for p, q in zip(meta['ep'][idx], meta['t'][idx])])
        feats['V-JEPA 2.1 mean (1024)'] = vmean[vi]
        feats['V-JEPA 2.1 4x4 grid (16384)'] = vgrid[vi]
    top = d / f'vjepa21L_top_g{args.get("grid", 2)}.npy'
    if top.exists():
        feats[f'V-JEPA 2.1 frozen {args.get("grid", 2)}x{args.get("grid", 2)} grid'] = np.asarray(
            np.load(top, mmap_mode='r')[idx], np.float32)
    feats['pixels 16x16 (256)'] = np.stack([np.asarray(Image.fromarray(frames[i]).convert('L').resize((16, 16)),
                                                       np.float32).ravel() for i in idx])

    res = {}
    for name, X in feats.items():
        res[name] = checks(X, obs, e, held)
        print(name, json.dumps({k: v for k, v in res[name].items() if k != 'readout_r2'}), flush=True)
    (out / 'results.json').write_text(json.dumps({'ckpt': a.ckpt, 'step': ck['step'], 'frames': int(len(idx)),
                                                   'held_episodes': int(len(held)), 'results': res}, indent=2))

    names = list(feats)
    lines = [f'# Kitchen latent maps: Slow SVReg vs frozen V-JEPA 2.1', '',
             f'{len(idx)} frames from {len(held)} held-out episodes (every 5th env step). Slow SVReg checkpoint at '
             f'step {ck["step"]}. Readouts: ridge, fit on half of the held-out episodes, R^2 on the other half.', '',
             '| | ' + ' | '.join(names) + ' |', '|---' * (len(names) + 1) + '|']
    for k, lab in (('J', 'jaggedness J (1 = smooth) ↓'), ('rho', 'cost-to-goal ρ ↑'), ('eff_dim', 'eff. dim')):
        lines.append(f'| {lab} | ' + ' | '.join(f'{res[n][k]:.2f}' for n in names) + ' |')
    for fac in FACTORS:
        if any(fac in res[n]['readout_r2'] for n in names):
            lines.append(f'| R² {fac} | ' + ' | '.join(f'{res[n]["readout_r2"].get(fac, float("nan")):.2f}'
                                                       for n in names) + ' |')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
