"""The two AntMaze predictors: the Push-T transformer with H-JEPA's tokens + geometry, or with geometry alone. 18 Dec 2026.

The transformer is the one of experiments/pusht/world_model.py (its Block is imported; 12 layers, width 512, 8 heads, 5 states of
context, causal over time, zero-initialised outputs that add a change to the present state). What differs from Push-T is only what
a state is made of:
  --inputs hjepa+geometry   4 tokens: the latents of H-JEPA levels 1, 2, 3 (384 each, frozen released model) and the geometry token
  --inputs geometry         1 token: the geometry token
The three levels are different spaces, so each has its own linear layer in and out, as content and geometry have on Push-T.
Training as on Push-T: teacher forcing at every position, squared error in units of each stream's variance, H-JEPA streams
(mean over the 3 levels) and geometry with equal weight, AdamW 3e-4, 1000 steps of warm-up, linear decay over the last 10 %.
Both models draw the same windows in the same order (same seed). Latents are computed once and kept on the GPU.

python experiments/antmaze_compare/world_model.py --inputs hjepa+geometry --tag hjepa_geometry_s0
-> checkpoints/antmaze_compare/<tag>.pt, results/antmaze_compare/<tag>.json
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from common import A, CK, RS, HJepa, Split, Windows, log_command, log_done
from experiments.pusht.world_model import HIST, Block
from train_geometry import encode_all, load_geometry


class AntWorld(nn.Module):
    def __init__(self, levels, d_geo=128, d_lat=384, width=512, depth=12, heads=8, act_emb=64):
        super().__init__()
        self.cfg = dict(levels=levels, d_geo=d_geo, d_lat=d_lat, width=width, depth=depth, heads=heads, act_emb=act_emb)
        self.levels, self.n = levels, levels + 1
        self.act = nn.Sequential(nn.Linear(A, act_emb), nn.SiLU(), nn.Linear(act_emb, act_emb))
        self.in_h = nn.ModuleList([nn.Linear(d_lat + act_emb, width) for _ in range(levels)])
        self.in_g = nn.Linear(d_geo + act_emb, width)
        self.pos_t = nn.Parameter(torch.randn(1, HIST, 1, width) * 0.02)
        self.pos_s = nn.Parameter(torch.randn(1, 1, self.n, width) * 0.02)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        for b in self.blocks:
            for q in (b.o, b.down):
                nn.init.normal_(q.weight, std=0.02 / (2 * depth) ** 0.5)
        self.norm = nn.RMSNorm(width)
        self.out_h, self.out_g = nn.ModuleList([nn.Linear(width, d_lat) for _ in range(levels)]), nn.Linear(width, d_geo)
        for o in (*self.out_h, self.out_g):                     # starts at "nothing changes"
            nn.init.zeros_(o.weight)
            nn.init.zeros_(o.bias)
        f = torch.arange(HIST).repeat_interleave(self.n)
        self.register_buffer("mask", f[:, None] >= f[None], persistent=False)
        for k, s in (("h_mean", (levels, d_lat)), ("h_std", (levels, 1)), ("g_mean", (d_geo,)), ("g_std", ())):
            self.register_buffer(k, torch.ones(s))

    def units(self, h, g):
        """raw latents -> zero mean, one common scale per stream (distances keep their shape)"""
        return (h - self.h_mean) / self.h_std if self.levels else h, (g - self.g_mean) / self.g_std

    def tokens(self, h, g, a, t0=0):
        """h (B, T, levels, 384), g (B, T, 128), a (B, T, 40) -> (B, T, n, width)"""
        e = self.act(a)
        x = [f(torch.cat([h[:, :, i], e], -1)) for i, f in enumerate(self.in_h)] + [self.in_g(torch.cat([g, e], -1))]
        return torch.stack(x, 2) + self.pos_t[:, t0:t0 + g.shape[1]] + self.pos_s

    def read(self, x, h, g):
        """transformer output (..., n, width) + present state -> predicted next state"""
        x = self.norm(x)
        if self.levels:
            h = h + torch.stack([f(x[..., i, :]) for i, f in enumerate(self.out_h)], -2)
        return h, g + self.out_g(x[..., -1, :])

    def forward(self, h, g, a):
        T = g.shape[1]
        x = self.tokens(h, g, a).flatten(1, 2)
        for b in self.blocks:
            x, _ = b(x, self.mask[:T * self.n, :T * self.n])
        return self.read(x.unflatten(1, (T, self.n)), h, g)

    def rollout(self, h, g, acts):
        """one present state and K <= HIST actions (B, K, 40) -> predicted geometry of states 1..K (key-value cache)"""
        gs, past = [], [None] * len(self.blocks)
        for k in range(acts.shape[1]):
            x = self.tokens(h[:, None], g[:, None], acts[:, k:k + 1], k)[:, 0]
            for i, b in enumerate(self.blocks):
                x, past[i] = b(x, None, past[i])
            h, g = self.read(x, h, g)
            gs.append(g)
        return torch.stack(gs, 1)


def load_world(path):
    st = torch.load(path, map_location="cuda", weights_only=True)
    m = AntWorld(**st["cfg"]).cuda()
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["model"].items()})
    return m.eval().requires_grad_(False), st


def latents(split, geo, hj, batch=1024):
    """(E, T, 3, 384) half and (E, T, 128) of every state"""
    g = encode_all(geo, split.px)
    if hj is None:
        return torch.zeros(split.E, split.T, 0, 384, device="cuda"), g
    px, qp, qv = split.px.reshape(-1, 64, 64, 3), torch.from_numpy(split.qpos).reshape(-1, 15), torch.from_numpy(split.qvel).reshape(-1, 14)
    h = torch.cat([hj(px[i:i + batch], qp[i:i + batch].cuda(), qv[i:i + batch].cuda()).half() for i in range(0, len(px), batch)])
    return h.reshape(split.E, split.T, 3, 384), g


@torch.no_grad()
def evaluate(m, hv, gv, va, K=5):
    """held-out geometry error after 1 and K model steps, relative to 'nothing changes'"""
    m.eval()
    t0 = torch.arange(0, va.T - K, K, device="cuda")
    e, t = torch.meshgrid(torch.arange(va.E, device="cuda"), t0, indexing="ij")
    e, t = e.reshape(-1, 1), t.reshape(-1, 1) + torch.arange(K + 1, device="cuda")
    err, cop = [], []
    for i in range(0, len(e), 1024):
        ei, ti = e[i:i + 1024], t[i:i + 1024]
        h, g = m.units(hv[ei[:, 0], ti[:, 0]].float(), gv[ei, ti])
        with torch.autocast("cuda", torch.bfloat16):
            p = m.rollout(h, g[:, 0], va.action[ei, ti[:, :-1]]).float()
        err.append((p - g[:, 1:]).pow(2).mean(-1))
        cop.append((g[:, :1] - g[:, 1:]).pow(2).mean(-1))
    r = torch.cat(err).mean(0) / torch.cat(cop).mean(0)
    m.train()
    return {f"geometry_err_vs_copy_{k}": r[k - 1].item() for k in range(1, K + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, choices=("hjepa+geometry", "geometry"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--geometry", default="geo_ant128")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cmd, start = log_command(), time.time()
    torch.cuda.set_per_process_memory_fraction(0.8)
    tr, va, geo = Split("train"), Split("val"), load_geometry(CK / f"{a.geometry}.pt")
    hj = HJepa() if a.inputs != "geometry" else None
    (ht, gt), (hv, gv) = latents(tr, geo, hj), latents(va, geo, hj)
    del tr.px, va.px, hj
    torch.cuda.empty_cache()
    torch.manual_seed(a.seed)
    m = AntWorld(3 if a.inputs != "geometry" else 0).cuda()
    m.g_mean.copy_(gt.mean((0, 1)))
    m.g_std.copy_((gt - m.g_mean).pow(2).mean().sqrt())
    for l in range(m.levels):
        q = ht[:, :, l].float()
        m.h_mean[l] = q.mean((0, 1))
        m.h_std[l] = (q - m.h_mean[l]).pow(2).mean().sqrt()
        del q
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), fused=True)
    win = Windows(tr.E, tr.T, HIST + 1, a.batch, a.seed + 1000)
    n_par = sum(p.numel() for p in m.parameters())
    log = dict(args=vars(a), cfg=m.cfg, parameters=n_par, tokens_per_state=m.n, train_episodes=tr.E, train_states=tr.E * tr.T, train_log=[], evals=[], status="running")
    print(f"{a.tag}: {n_par / 1e6:.1f} M parameters, {m.n} tokens per state, prepared in {(time.time() - start) / 60:.1f} min", flush=True)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        for q in opt.param_groups:
            q["lr"] = a.lr * min(1.0, step / a.warmup, (a.steps - step + 1) / (0.1 * a.steps))
        e, t = win.next()
        h, g = m.units(ht[e, t].float(), gt[e, t])
        with torch.autocast("cuda", torch.bfloat16):
            ph, pg = m(h[:, :-1], g[:, :-1], tr.action[e, t[:, :-1]])
        lg = (pg.float() - g[:, 1:]).pow(2).mean()
        lh = (ph.float() - h[:, 1:]).pow(2).mean() if m.levels else lg.new_zeros(())
        opt.zero_grad(set_to_none=True)
        (lh + lg).backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == 1:
            rec = dict(step=step, hjepa=lh.item(), geometry=lg.item())
            log["train_log"].append(rec)
            if not np.isfinite(rec["hjepa"] + rec["geometry"]):
                raise SystemExit(f"loss is not finite at step {step}")
            if step % 2500 == 0 or step == 1:
                print(f"step {step}  hjepa {rec['hjepa']:.4f}  geometry {rec['geometry']:.5f}  {step / (time.time() - t0):.1f} it/s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ev = dict(step=step, minutes=(time.time() - t0) / 60, **evaluate(m, hv, gv, va))
            log["evals"].append(ev)
            log["status"] = "done" if step == a.steps else "running"
            print("EVAL " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in ev.items()), flush=True)
            (RS / f"{a.tag}.json").write_text(json.dumps(log, indent=1))
            torch.save(dict(model=m.state_dict(), cfg=m.cfg, step=step, geometry=a.geometry, args=vars(a)), CK / f"{a.tag}.pt")
    log_done(cmd, start, f"{a.steps} steps, training {(time.time() - t0) / 60:.1f} min, peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")


if __name__ == "__main__":
    main()
