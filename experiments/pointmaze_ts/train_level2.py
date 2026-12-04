"""Level 2 of the many-maze H-JEPA as a real JEPA (4 Dec 2026): the same network and loss as level 1 (train_many.py), its own projector (latent) and its own
predictor, but one step is 10 env steps instead of 5 (--skip 2). Starts from level 1's weights; the action encoder is new (2 x 5 x 2 numbers).
DINOv2 frozen, target with stop-gradient, 0.1 x curvature, variance floors over all mazes and inside each maze, as level 1.

Test, the 40 random mazes never trained on, from ONE picture: ball position read from the prediction (small network fitted on training mazes, one per level)
10, 20, 40 and 80 env steps ahead; level 1 gets there in twice as many steps.
python experiments/pointmaze_ts/train_level2.py [--steps 25000] -> checkpoints/ts_many/level2_x2.pt, results/pointmaze_ts/many_mazes/level2_x2.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import torch.nn.functional as F

from experiments.pointmaze_ts.eval_s2 import load_many
from experiments.pointmaze_ts.train_many import Frames, encode
from experiments.pointmaze_ts.ts_world import ROOT, World
from system2.safe_runtime import Checkpointer

PARTS = lambda wm: dict(projector=wm.encoder.projector, predictor=wm.predictor, action=wm.action_encoder, proprio=wm.proprio_encoder)


def widen(wm, skip):
    """a new action encoder for `skip` model steps in one"""
    from models.proprio import ProprioceptiveEmbedding
    wm.action_encoder = ProprioceptiveEmbedding(num_frames=wm.num_hist, tubelet_size=1, in_chans=10 * skip, emb_dim=10).to(next(wm.predictor.parameters()).device)


def load_level2(name="level2_x2"):
    """World whose wm is level 2"""
    W = World(limits=False); st = torch.load(ROOT / "checkpoints" / "ts_many" / f"{name}.pt", map_location="cpu", weights_only=False); widen(W.wm, st["args"]["skip"])
    for k, m in PARTS(W.wm).items():
        m.load_state_dict({n: x.float() if x.is_floating_point() else x for n, x in st["model"][k].items()})
    W.wm.eval().requires_grad_(False); return W, st["args"]["skip"]


@torch.no_grad()
def roll(wm, fr, e, skip, n, batch=256):
    """from the first picture of episodes e, n steps of this level -> visual latents (len(e), n, 384)"""
    o = []
    for b in e.split(batch):
        u = fr.act[b, :n * skip].unflatten(1, (n, skip)).flatten(2)
        with torch.autocast("cuda", torch.bfloat16):
            z, _ = wm.rollout(dict(visual=fr.images(b, torch.zeros_like(b))[:, None], proprio=fr.prop[b, :1]), u)
        o.append(z["visual"][:, 1:].flatten(2).float())
    return torch.cat(o)


def test(levels, tr, te):
    """levels: {name: (wm, skip)}"""
    from experiments.pointmaze_ts.slow_many import reader
    dv = tr.prop.device; rnd = torch.as_tensor([str(n).startswith("rand") for n in te.names], device=dv)[te.maze]; E = torch.nonzero(rnd)[:, 0]; xy = lambda fr, e, t: torch.as_tensor(fr.S, device=dv).float()[e, t, :2]; R = {}
    for name, (wm, skip) in levels.items():
        wm.eval(); D = []
        for lo, hi in ((0, 800), (800, 900)):
            e = torch.nonzero((tr.maze >= lo) & (tr.maze < hi))[:, 0]; ee, tt = e.repeat_interleave(20), torch.arange(20, device=dv).repeat(len(e)); D += [encode(wm, tr, ee, tt), xy(tr, ee, tt)]
        rd = reader(*D); ee, tt = E.repeat_interleave(20), torch.arange(20, device=dv).repeat(len(E)); w = (rd(encode(wm, te, ee, tt)) - xy(te, ee, tt)).norm(dim=1); p = roll(wm, te, E, skip, 16 // skip); r = dict(where_median=round(w.median().item(), 3), where_wrong=round((w > 0.75).float().mean().item(), 3), ahead={})
        for env in (10, 20, 40, 80):
            k = env // 5; e = (rd(p[:, k // skip - 1]) - xy(te, E, torch.full_like(E, k))).norm(dim=1); r["ahead"][env] = dict(steps=k // skip, median=round(e.median().item(), 3), wrong=round((e > 0.75).float().mean().item(), 3))
        R[name] = r; print("TEST", name, json.dumps(r), flush=True)
    R["does not move"] = {env: round((xy(te, E, torch.zeros_like(E)) - xy(te, E, torch.full_like(E, env // 5))).norm(dim=1).median().item(), 3) for env in (10, 20, 40, 80)}; return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip", type=int, default=2); ap.add_argument("--steps", type=int, default=25000); ap.add_argument("--mazes", type=int, default=16); ap.add_argument("--wins", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--enc-lr", type=float, default=1e-4); ap.add_argument("--name", default="level2_x2"); a = ap.parse_args(); torch.manual_seed(0)
    W = World(); load_many(W, "long_f05"); wm, dv, k = W.wm, W.device, a.skip; wm.decoder, wm.train_decoder = None, False; wm.straighten, wm.straighten_scale, wm.curvature_mode = True, 0.1, "cos"; widen(wm, k); wm.requires_grad_(False); P = PARTS(wm)
    for m in P.values():
        m.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=P["projector"].parameters(), lr=a.enc_lr), dict(params=[p for q in ("predictor", "action", "proprio") for p in P[q].parameters()], lr=a.lr)]); base = [g["lr"] for g in opt.param_groups]; ck = Checkpointer(ROOT / "data" / "many_mazes" / "runs" / a.name / "ckpt.pt", every_min=10); st = ck.load(); step = 0; hist = []
    if st:
        for q, m in P.items():
            m.load_state_dict(st["model"][q])
        opt.load_state_dict(st["opt"]); step, hist = st["step"], st["hist"]
    tr, te = Frames("train", W), Frames("test", W); nM, T, H = len(tr.names), tr.S.shape[1], wm.num_hist + wm.num_pred; wm.train(); t0, s0, acc = time.time(), step, {}; print(f"[{a.name}] one step = {5 * k} env steps, {sum(p.numel() for m in P.values() for p in m.parameters()) / 1e6:.1f} M trained, from step {step}", flush=True)
    while step < a.steps:
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / a.steps)))
        mz = torch.randint(0, nM, (a.mazes,), device=dv).repeat_interleave(a.wins); e = mz * tr.eps + torch.randint(0, tr.eps, mz.shape, device=dv); t = torch.randint(0, T - H * k + 1, mz.shape, device=dv); ee, tt = e[:, None].expand(-1, H), t[:, None] + k * torch.arange(H, device=dv); vis = tr.images(ee.flatten(), tt.flatten()).unflatten(0, (len(e), H)); act = torch.cat([tr.act[ee, tt + i] for i in range(k)], -1)
        with torch.autocast("cuda", torch.bfloat16):
            z = wm.encode(dict(visual=vis, proprio=tr.prop[ee, tt]), act); zh = wm.predict(z[:, :wm.num_hist])
        z, zh = z.float(), zh.float(); pred = F.mse_loss(zh[..., :-wm.action_dim], z[:, 1:, :, :-wm.action_dim].detach()); v = wm.visual_only(z); curv = wm.total_curvature(v, mode="cos"); f = v.reshape(a.mazes, -1, v.shape[-1]); u = F.normalize(torch.randn(v.shape[-1], 256, device=dv), dim=0)
        sa, si = (f.flatten(0, 1) @ u).std(0), ((f - f.mean(1, True)) @ u).pow(2).mean((0, 1)).add(1e-6).sqrt(); reg = F.relu(0.5 - sa).pow(2).mean() / 0.25 + F.relu(0.25 - si).pow(2).mean() / 0.0625; loss = pred + 0.1 * curv + reg
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0); opt.step(); step += 1
        for q, x in dict(pred=pred, curv=curv, reg=reg, std_all=sa.mean(), std_in=si.mean()).items():
            acc.setdefault(q, []).append(x.detach())
        if step % 500 == 0:
            h = dict(step=step, **{q: round(torch.stack(x).mean().item(), 4) for q, x in acc.items()}); acc = {}; hist.append(h); print(h, f"{1000 * (time.time() - t0) / (step - s0):.0f} ms/step", flush=True); assert np.isfinite(h["pred"]); ck.maybe_save(lambda: dict(model={q: m.state_dict() for q, m in P.items()}, opt=opt.state_dict(), step=step, hist=hist, args=vars(a)))
    torch.save(dict(model={q: {n: (x.half().cpu() if x.is_floating_point() else x.cpu()) for n, x in m.state_dict().items()} for q, m in P.items()}, step=step, args=vars(a)), ROOT / "checkpoints" / "ts_many" / f"{a.name}.pt")
    W1 = World(limits=False); load_many(W1, "long_f05"); R = test({"level 1": (W1.wm, 1), "level 2": (wm, k)}, tr, te); (ROOT / "results" / "pointmaze_ts" / "many_mazes" / f"{a.name}.json").write_text(json.dumps(dict(args=vars(a), history=hist, test=R), indent=1)); print("RESULT", json.dumps(R), flush=True)


if __name__ == "__main__":
    main()
