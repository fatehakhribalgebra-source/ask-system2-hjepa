"""The geometry head on visual AntMaze: ResNet, 128 numbers, Slow SVReg, images only. 18 Dec 2026.

The AntMaze geometry model of 9 Dec (experiments/antmaze/joint, j_svreg_s0) was only on the PC and is lost, so the head is trained
again with the same level-1 recipe: system2.slow_svreg.Encoder with BatchNorm and flatten readout (the paper's maze column), gated
residual predictor (depth 6, width 384, 3-state history), loss = prediction (summed over the latent) + 10 SVReg + 0.1 slowness of
the last 1/8, no stop-gradient, Adam 1e-3 (encoder), AdamW 5e-4 (predictor), batch 32 windows of 4 states. One difference: no
proprio input. As on Push-T the head sees images only, so geometry is not mixed with the ant's joint angles.

python experiments/antmaze_compare/train_geometry.py --tag geo_ant128
-> checkpoints/antmaze_compare/<tag>.pt, results/antmaze_compare/<tag>.json
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from common import A, CK, RS, Split, Windows, log_command, log_done
from system2.slow_svreg import Encoder, GatedResidualPredictor, cost_to_goal_rho, jaggedness, participation_ratio, ridge_r2, slowness, svreg

H = 4


class Geometry(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.d = d
        self.enc = Encoder(d, norm="bn", readout="flatten", stem_stride=1, img=64)
        self.pred = GatedResidualPredictor(d, A, depth=6, width=384, heads=6, hist=H - 1)

    def encode(self, px):
        """uint8 (..., 64, 64, 3) -> (..., d)"""
        x = px.reshape(-1, 64, 64, 3).permute(0, 3, 1, 2).float() / 255
        return self.enc(x).reshape(*px.shape[:-3], self.d)


def load_geometry(path):
    st = torch.load(path, map_location="cuda", weights_only=True)
    m = Geometry(st["d"]).cuda()
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["model"].items()})
    return m.eval().requires_grad_(False)


@torch.no_grad()
def encode_all(m, px, batch=2048):
    f = px.reshape(-1, 64, 64, 3)
    out = []
    for i in range(0, len(f), batch):
        with torch.autocast("cuda", torch.bfloat16):
            out.append(m.encode(f[i:i + batch]).float())
    return torch.cat(out).reshape(*px.shape[:2], -1)


@torch.no_grad()
def evaluate(m, tr, va):
    """position readout (ridge, fitted on 100 training episodes), latent distance against true distance, one-step error"""
    m.eval()
    ztr, zv = encode_all(m, tr.px[:: max(1, tr.E // 100)]), encode_all(m, va.px)
    xtr = tr.xy[:: max(1, tr.E // 100)].reshape(-1, 2).astype(np.float64)
    xv = va.xy.reshape(-1, 2).astype(np.float64)
    a, b = ztr.reshape(-1, m.d).cpu().numpy(), zv.reshape(-1, m.d).cpu().numpy()
    w = torch.arange(va.T - H + 1, device="cuda")[:, None] + torch.arange(H, device="cuda")
    e = c = 0
    for i in range(0, va.E, 25):
        z, act = zv[i:i + 25][:, w].flatten(0, 1), va.action[i:i + 25][:, w[:, :-1]].flatten(0, 1)
        with torch.autocast("cuda", torch.bfloat16):
            zh = m.pred(z[:, :-1], act)[:, -1].float()
        e, c = e + (zh - z[:, -1]).pow(2).sum().item(), c + (z[:, -2] - z[:, -1]).pow(2).sum().item()
    m.train()
    return dict(xy_r2=float(ridge_r2(a, xtr, b, xv).mean()), rho=cost_to_goal_rho(b, xv), PR=participation_ratio(b),
                J=float(np.nanmean([jaggedness(z) for z in zv.cpu().numpy()])), pred_vs_copy=e / c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="geo_ant128")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cmd, t0 = log_command(), time.time()
    torch.cuda.set_per_process_memory_fraction(0.8)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    tr, va = Split("train"), Split("val")
    m = Geometry().cuda()
    opts = [torch.optim.Adam(m.enc.parameters(), lr=1e-3), torch.optim.AdamW(m.pred.parameters(), lr=5e-4)]
    win = Windows(tr.E, tr.T, H, a.batch, a.seed)
    CK.mkdir(parents=True, exist_ok=True)
    RS.mkdir(parents=True, exist_ok=True)
    log = dict(args=vars(a), train_episodes=tr.E, val_episodes=va.E, train_log=[], evals=[], status="running")
    print(f"{tr.E} x {tr.T} training states, encoder {sum(p.numel() for p in m.enc.parameters()) / 1e6:.1f} M", flush=True)
    t1 = time.time()
    for step in range(1, a.steps + 1):
        e, t = win.next()
        with torch.autocast("cuda", torch.bfloat16):
            z = m.encode(tr.px[e, t])
            zh = m.pred(z[:, :-1], tr.action[e, t[:, :-1]])
        z, zh = z.float(), zh.float()
        pred, reg, slow = (zh - z[:, 1:]).pow(2).sum(-1).mean(), svreg(z.reshape(-1, m.d), 256), slowness(z[..., -(m.d // 8):])
        loss = pred + a.lam * reg + slow / a.lam
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        for o in opts:
            o.step()
        if step % 500 == 0 or step == 1:
            rec = dict(step=step, pred=pred.item(), svreg=reg.item(), slow=slow.item())
            log["train_log"].append(rec)
            if not np.isfinite(rec["pred"]):
                raise SystemExit(f"loss is not finite at step {step}")
            print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()) + f"  {step / (time.time() - t1):.1f} it/s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ev = dict(step=step, minutes=(time.time() - t1) / 60, **evaluate(m, tr, va))
            log["evals"].append(ev)
            log["status"] = "done" if step == a.steps else "running"
            print("EVAL " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in ev.items()), flush=True)
            (RS / f"{a.tag}.json").write_text(json.dumps(log, indent=1))
            torch.save(dict(model=m.state_dict(), step=step, d=m.d, args=vars(a)), CK / f"{a.tag}.pt")
    log_done(cmd, t0, f"{a.steps} steps")


if __name__ == "__main__":
    main()
