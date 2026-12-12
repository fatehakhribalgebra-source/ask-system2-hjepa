# Copied from experiments/antmaze/l23/train_ant_l23.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Levels 2 and 3 for AntMaze on top of our level 1, the H-JEPA recipe with Slow SVReg (8 Dec 2026, stage 2a).

Plan: docs/notes/2026-12-08_queue_levels.md. Level 1 is frozen here (its latents are cached by
experiments/antmaze/l1/encode_l1.py: one 384-d latent per model step = 5 env steps). Each upper level, as H-JEPA's
config/train/ant_hjepa_l3.yaml:
  encoder    LayerNorm -> Linear 384 -> 384 -> GELU -> Linear 384  (latent_mlp) on every 2nd latent of the level below
  action     learned macro-action: a small transformer over the stride+1 = 3 lower latents of one upper step -> 4
             numbers + LayerNorm (H-JEPA's SequenceEncoder, max_chunk 3)
  predictor  gated residual, causal over the history (system2/slow_svreg.GatedResidualPredictor, c0 = 0.1, depth 5)
Loss per level (Slow SVReg, as ask/worldmodel/slow_svreg.py and experiments/pointmaze_ts/train_levels.py; no stop-gradient):
  pred + lam * SVReg(z) + beta * slowness(last 1/8 of z)      lam 30, beta 1/lam (paper Table 6)
Levels 2 and 3 train together: level 3's loss also reaches level 2's encoder (end to end, as H-JEPA).
Strides: level 2 = 2 model steps (10 env steps), level 3 = 4 model steps (20 env steps).

Memory: train latents (1.5 GB fp16) are copied to the GPU in chunks; nothing big stays in RAM.

python experiments/antmaze/l23/train_ant_l23.py --latents data/ant_l1/latents/<tag> --tag smoke --max-minutes 3
-> data/ant_l23/runs/<tag>/ckpt.pt (resumes), results/antmaze/l23/<tag>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn as nn

from ask.system2.safe_runtime import Checkpointer, StepMeter, apply_limits
from ask.worldmodel.slow_svreg import (GatedResidualPredictor, cost_to_goal_rho, jaggedness, participation_ratio, ridge_r2,
                                slowness, svreg)

STRIDE = 2
W1 = 17                     # level-1 latents per window: level 2 at 0,2,..,16 (9), level 3 at 0,4,..,16 (5)


class MacroAction(nn.Module):
    """H-JEPA's SequenceEncoder: chunk of lower latents (B, T, L, D) -> (B, T, 4)."""

    def __init__(self, D=384, out=4, d_model=64, max_chunk=STRIDE + 1):
        super().__init__()
        self.step = nn.Linear(D, d_model)
        self.pos = nn.Parameter(torch.zeros(max_chunk + 1, d_model)); nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, 2, 2 * d_model, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 1)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model), nn.Linear(d_model, out))
        self.ln = nn.LayerNorm(out, eps=1e-6)

    def forward(self, x):
        B, T, L, D = x.shape
        h = self.step(x.reshape(B * T, L, D)) + self.pos[1:L + 1]
        h = torch.cat([self.pos[0].expand(B * T, 1, -1), h], 1)
        return self.ln(self.head(self.enc(h)[:, 0])).reshape(B, T, -1)


class Level(nn.Module):
    def __init__(self, D=384, hist=9, lam=30.0, beta=None, slow_frac=1 / 8, depth=5):
        super().__init__()
        self.enc = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 384), nn.GELU(), nn.Linear(384, D))
        self.act = MacroAction(D)
        self.pred = GatedResidualPredictor(D, 4, depth=depth, hist=hist)
        self.lam, self.beta = lam, (1 / lam if beta is None else beta)
        self.k = max(1, round(D * slow_frac)); self.D = D

    def chunks(self, low):
        """low (B, n, D) lower latents -> chunks (B, (n-1)//2, 3, D) of one upper step each."""
        n = (low.shape[1] - 1) // STRIDE
        idx = torch.arange(n, device=low.device)[:, None] * STRIDE + torch.arange(STRIDE + 1, device=low.device)
        return low[:, idx]

    def loss(self, low):
        """low (B, n, D) with n odd: upper latents at low[:, ::2], actions from the chunks between them."""
        z = self.enc(low[:, ::STRIDE])                                   # (B, m, D), m = (n+1)/2
        a = self.act(self.chunks(low))                                   # (B, m-1, 4)
        zh = self.pred(z[:, :-1], a)
        pred = (zh - z[:, 1:]).pow(2).sum(-1).mean()
        reg = svreg(z.reshape(-1, self.D))
        slow = slowness(z[..., -self.k:])
        copy = (z[:, :-1] - z[:, 1:]).pow(2).sum(-1).mean().detach()     # "nothing changes" baseline
        return pred + self.lam * reg + self.beta * slow, z, dict(pred=pred.item(), svreg=reg.item(), slow=slow.item(),
                                                                  pred_vs_copy=(pred / (copy + 1e-9)).item(),
                                                                  gate=self.pred.c.abs().mean().item())


def load(path, split, dv, max_eps=0):
    Z = np.load(path / f"{split}_z.npy", mmap_mode="r")
    XY = np.load(path / f"{split}_xy.npy", mmap_mode="r")
    E = len(Z) if not max_eps else min(max_eps, len(Z))
    out = torch.empty((E, *Z.shape[1:]), dtype=torch.float16, device=dv)
    for i in range(0, E, 1000):                                          # 1000 episodes = 61 MB at a time
        out[i:i + 1000] = torch.from_numpy(np.ascontiguousarray(Z[i:min(E, i + 1000)])).to(dv)
    return out, np.asarray(XY[:E])


@torch.no_grad()
def map_checks(L2, L3, Zv, XYv, Zf, XYf):
    """Per level, on held-out val episodes: xy ridge R2 (fit on train), J, cost-to-goal rho, PR, pred vs copy."""
    L2.eval(); L3.eval()
    res = {}

    def upper(Z):
        z1 = Z.float()
        z2 = L2.enc(z1[:, ::STRIDE])                    # (E, 40, D)  every 10 env steps
        z3 = L3.enc(z2[:, ::STRIDE])                    # (E, 20, D)  every 20 env steps
        return {1: z1, 2: z2, 3: z3}

    Uf, Uv = upper(Zf), upper(Zv)
    for lv, s in ((1, 1), (2, STRIDE), (3, STRIDE * STRIDE)):
        zf = Uf[lv].cpu().numpy(); zv = Uv[lv].cpu().numpy()
        yf, yv = XYf[:, ::s][:, :zf.shape[1]], XYv[:, ::s][:, :zv.shape[1]]
        r2 = ridge_r2(zf.reshape(-1, zf.shape[-1])[:30000], yf.reshape(-1, 2)[:30000], zv.reshape(-1, zv.shape[-1]), yv.reshape(-1, 2))
        res[f"z{lv}"] = dict(xy_r2=round(float(r2.mean()), 3), J=round(float(np.nanmean([jaggedness(e) for e in zv])), 3),
                             rho=round(cost_to_goal_rho(zv.reshape(-1, zv.shape[-1]), yv.reshape(-1, 2)), 3),
                             PR=round(participation_ratio(zv.reshape(-1, zv.shape[-1])), 1))
    for lv, Lm, low in ((2, L2, Uv[1]), (3, L3, Uv[2])):
        _, _, p = Lm.loss(low[:, :W1 if lv == 2 else 9])
        res[f"z{lv}"]["pred_vs_copy"] = round(p["pred_vs_copy"], 3)
    L2.train(); L3.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latents", required=True, help="folder from encode_l1.py")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam", type=float, default=30.0)
    ap.add_argument("--max-eps", type=int, default=0, help="train episodes to use (0 = all encoded)")
    a = ap.parse_args()
    apply_limits(); torch.manual_seed(0)
    dv = torch.device("cuda"); P = ROOT / a.latents
    Zt, _ = load(P, "train", dv, a.max_eps)
    Zv, XYv = load(P, "val", dv, 300)
    Zf, XYf = Zt[:300], np.load(P / "train_xy.npy", mmap_mode="r")[:300]
    print(f"[{a.tag}] train {tuple(Zt.shape)} val {tuple(Zv.shape)} on GPU ({Zt.numel() * 2 / 2**30:.2f} GB)", flush=True)
    L2 = Level(hist=(W1 - 1) // STRIDE, lam=a.lam).to(dv)              # 8 level-2 transitions per window
    L3 = Level(hist=(W1 - 1) // (STRIDE * STRIDE), lam=a.lam).to(dv)   # 4 level-3 transitions per window
    opt = torch.optim.AdamW(list(L2.parameters()) + list(L3.parameters()), lr=a.lr, weight_decay=1e-4)
    ck = Checkpointer(ROOT / "data" / "ant_l23" / "runs" / a.tag / "ckpt.pt", every_min=15)
    st = ck.load(); step, spent, hist = 0, 0.0, []
    if st:
        L2.load_state_dict(st["L2"]); L3.load_state_dict(st["L3"]); opt.load_state_dict(st["opt"])
        step, spent, hist = st["step"], st["spent"], st["hist"]; print(f"resumed at {step}", flush=True)
    state = lambda: dict(L2=L2.state_dict(), L3=L3.state_dict(), opt=opt.state_dict(), step=step, spent=spent, hist=hist, args=vars(a))
    out = ROOT / "results" / "antmaze" / "l23" / f"{a.tag}.json"; out.parent.mkdir(parents=True, exist_ok=True)
    meter = StepMeter(ROOT / "logs" / "jobs" / f"train_ant_l23_{a.tag}.meter.json")
    n = sum(p.numel() for p in list(L2.parameters()) + list(L3.parameters()))
    print(f"[{a.tag}] levels 2+3: {n / 1e6:.2f} M parameters", flush=True)

    def report(L=None):
        hist.append(dict(step=step, train_min=round(spent / 60, 2), **(L or {}), eval=map_checks(L2, L3, Zv, XYv, Zf, XYf)))
        out.write_text(json.dumps(dict(args=vars(a), meter=meter.summary(), history=hist), indent=1))
        print(f"EVAL step {step} ({hist[-1]['train_min']} min) {hist[-1]['eval']}", flush=True)

    if not hist:
        report()
    E, T = Zt.shape[:2]; t0 = time.time(); acc = {}
    while step < a.steps and not (a.max_minutes and spent > a.max_minutes * 60):
        e = torch.randint(0, E, (a.batch,), device=dv)
        s = torch.randint(0, T - W1 + 1, (a.batch,), device=dv)
        z1 = Zt[e[:, None], s[:, None] + torch.arange(W1, device=dv)].float()           # (B, 17, 384)
        l2, z2, p2 = L2.loss(z1)                                                       # z2: (B, 9, D)
        l3, _, p3 = L3.loss(z2)                                                        # level 3 on level 2's latents
        loss = l2 + l3
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(L2.parameters()) + list(L3.parameters()), 1.0)
        opt.step(); step += 1; meter.step()
        for k, v in {**{f"l2_{k}": v for k, v in p2.items()}, **{f"l3_{k}": v for k, v in p3.items()}}.items():
            acc.setdefault(k, []).append(v)
        if step % 200 == 0:
            now = time.time(); spent += now - t0; t0 = now
            L = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}; acc = {}
            if not np.isfinite(L["l2_pred"] + L["l3_pred"]):
                raise RuntimeError(f"loss is not finite at step {step}")
            print(f"  step {step} {L} {1000 * spent / step:.1f} ms/step", flush=True)
            ck.maybe_save(state)
            if step % a.eval_every == 0:
                report(L)
            t0 = time.time()
    if hist[-1]["step"] != step:
        report()
    ck.save(state())
    print("RESULT", json.dumps(meter.write()), flush=True)


if __name__ == "__main__":
    main()
