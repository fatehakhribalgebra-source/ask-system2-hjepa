"""The content-geometry world model on Push-T: one transformer that predicts the next (content, geometry) step. 16 Dec 2026.

Per state (one frame every 5 env steps):
  content   frozen DINOv2 ViT-S/14 patch tokens as DINO-WM reads them (196 px -> 14 x 14 x 384); grid < 14 averages them
  geometry  one token from the frozen Push-T where head (train_geometry.py), any size: each stream has its own linear layer in
            and out, so content and geometry sizes do not have to match
The 10-d embedded action is appended to every token of its state (DINO-WM), all tokens of the last 3 states go into ONE
transformer with a block-causal mask (a state sees itself and the past), and the output at state t is the next state's content
and geometry, both as a change added to the present one. Trained by teacher forcing: the mean squared error of each stream in
units of that stream's variance, added with equal weight. Images only (DINO-WM's proprio input is left out).

python experiments/pusht/world_model.py --geometry checkpoints/pusht/geo_resnet128_fp16.pt --tag joint
-> checkpoints/pusht/<tag>.pt, <tag>_fp16.pt, results/pusht/joint/<tag>.json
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
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from experiments.mouse.encode_dino import load_dino
from experiments.pusht.data import SKIP, Split, Windows
from experiments.pusht.train_geometry import H, encode_idx, load_geometry, map_checks

HIST = H - 1


class Content:
    """frozen DINOv2 patch tokens: uint8 (..., 224, 224, 3) -> (..., grid^2, 384)."""

    def __init__(self, grid):
        self.grid, self.dino = grid, load_dino("cuda").requires_grad_(False)

    @torch.no_grad()
    def __call__(self, px):
        x = px.reshape(-1, *px.shape[-3:]).permute(0, 3, 1, 2).float() / 255
        x = TF.resize((x - 0.5) / 0.5, [196, 196], antialias=True)
        with torch.autocast("cuda", torch.bfloat16):
            z = self.dino.forward_features(x)["x_norm_patchtokens"]
        z = z.float()
        if self.grid < 14:
            z = F.adaptive_avg_pool2d(z.transpose(1, 2).reshape(len(z), -1, 14, 14), self.grid).flatten(2).transpose(1, 2)
        return z.reshape(*px.shape[:-3], self.grid ** 2, z.shape[-1])


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.qkv, self.o = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n2, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))


class WorldModel(nn.Module):
    def __init__(self, grid=14, d_geo=128, d_con=384, width=384, depth=6, heads=6, act_emb=10):
        super().__init__()
        self.cfg = dict(grid=grid, d_geo=d_geo, d_con=d_con, width=width, depth=depth, heads=heads, act_emb=act_emb)
        self.n = grid ** 2 + 1
        self.act = nn.Linear(SKIP * 2, act_emb)
        self.in_c, self.in_g = nn.Linear(d_con + act_emb, width), nn.Linear(d_geo + act_emb, width)
        self.pos = nn.Parameter(torch.randn(1, HIST, self.n, width) * 0.02)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.norm, self.out_c, self.out_g = nn.LayerNorm(width), nn.Linear(width, d_con), nn.Linear(width, d_geo)
        for o in (self.out_c, self.out_g):                      # starts at "nothing changes"
            nn.init.zeros_(o.weight)
            nn.init.zeros_(o.bias)
        f = torch.arange(HIST).repeat_interleave(self.n)
        self.register_buffer("mask", f[:, None] >= f[None], persistent=False)
        for k, s in (("c_mean", (d_con,)), ("c_std", ()), ("g_mean", (d_geo,)), ("g_std", ()), ("c_pair", ()), ("g_pair", ())):
            self.register_buffer(k, torch.ones(s))

    def units(self, c, g):
        """raw content and geometry -> zero mean, one common scale per stream (distances keep their shape)."""
        return (c - self.c_mean) / self.c_std, (g - self.g_mean) / self.g_std

    def forward(self, c, g, a):
        """c (B, T, n - 1, Dc), g (B, T, Dg), both in units; a (B, T, 10) -> the next state's (c, g) at every t."""
        B, T = g.shape[:2]
        e = self.act(a)
        x = torch.cat([self.in_c(torch.cat([c, e[:, :, None].expand(-1, -1, self.n - 1, -1)], -1)),
                       self.in_g(torch.cat([g, e], -1))[:, :, None]], 2)
        x = (x + self.pos[:, :T]).flatten(1, 2)
        mask = None if T == 1 else self.mask[:T * self.n, :T * self.n]
        for b in self.blocks:
            x = b(x, mask)
        x = self.norm(x).unflatten(1, (T, self.n))
        return c + self.out_c(x[:, :, :-1]), g + self.out_g(x[:, :, -1])

    def rollout(self, c, g, acts):
        """one present state (B, n - 1, Dc), (B, Dg) and K actions (B, K, 10) -> predicted states 1..K."""
        cs, gs = [c], [g]
        for k in range(acts.shape[1]):
            lo = max(0, k + 1 - HIST)
            cn, gn = self(torch.stack(cs[lo:], 1), torch.stack(gs[lo:], 1), acts[:, lo:k + 1])
            cs.append(cn[:, -1])
            gs.append(gn[:, -1])
        return torch.stack(cs[1:], 1), torch.stack(gs[1:], 1)


def load_world_model(path):
    st = torch.load(path, map_location="cuda", weights_only=True)
    m = WorldModel(**st["cfg"]).cuda()
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["model"].items()})
    return m.eval().requires_grad_(False), st


@torch.no_grad()
def set_units(m, content, geo, tr, idx):
    c, g = encode_idx(content, tr, idx), encode_idx(geo.encode, tr, idx)
    m.c_mean.copy_(c.mean((0, 1)))
    m.c_std.copy_((c - m.c_mean).pow(2).mean().sqrt())
    m.g_mean.copy_(g.mean(0))
    m.g_std.copy_((g - m.g_mean).pow(2).mean().sqrt())
    c, g = m.units(c, g)
    p = torch.randperm(len(g), device="cuda")                   # distance of two random states: the planner's unit
    m.c_pair.copy_((c - c[p]).pow(2).mean())
    m.g_pair.copy_((g - g[p]).pow(2).mean())


@torch.no_grad()
def evaluate(m, cv, gv, va, K=5):
    """held-out: one-step and K-step (25 env steps) error of each stream, relative to 'nothing changes'."""
    m.eval()
    w = torch.from_numpy(va.starts(K + 1)[:, None] + np.arange(K + 1)).cuda()
    act, err, copy = torch.from_numpy(va.action).cuda(), [], []
    for i in range(0, len(w), 64):
        j = w[i:i + 64]
        c, g = cv[j].float(), gv[j]
        with torch.autocast("cuda", torch.bfloat16):
            pc, pg = m.rollout(c[:, 0], g[:, 0], act[j[:, :-1]])
        err.append(torch.stack([(pc.float() - c[:, 1:]).pow(2).mean((2, 3)), (pg.float() - g[:, 1:]).pow(2).mean(2)], 2))
        copy.append(torch.stack([(c[:, :1] - c[:, 1:]).pow(2).mean((2, 3)), (g[:, :1] - g[:, 1:]).pow(2).mean(2)], 2))
    e, k = torch.cat(err).mean(0), torch.cat(copy).mean(0)
    m.train()
    return {f"{s}_{q}{t}": v[t - 1, n].item() for n, s in enumerate(("content", "geometry")) for q, v in (("err", e), ("copy", k)) for t in (1, K)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="joint")
    ap.add_argument("--geometry", default="checkpoints/pusht/geo_resnet128_fp16.pt")
    ap.add_argument("--grid", type=int, default=14)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    tr, va = Split("train"), Split("val")
    content, geo = Content(a.grid), load_geometry(ROOT / a.geometry)
    m = WorldModel(a.grid, geo.d).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
    ck, rs = ROOT / "checkpoints/pusht", ROOT / "results/pusht/joint"
    rs.mkdir(parents=True, exist_ok=True)
    full, start = ck / f"{a.tag}.pt", 0
    log = dict(args=vars(a), cfg=m.cfg, train_log=[], evals=[], status="running")
    if full.exists():
        st = torch.load(full, map_location="cuda", weights_only=True)
        m.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start, log = st["step"], json.loads((rs / f"{a.tag}.json").read_text())
        log["train_log"] = [r for r in log["train_log"] if r["step"] <= start]
        print(f"resumed at step {start}", flush=True)
    else:
        idx = np.sort(np.random.default_rng(5).choice(tr.n, 2000, replace=False))
        set_units(m, content, geo, tr, idx)
        fit = np.sort(np.random.default_rng(123).choice(tr.n, 3000, replace=False))      # what the content itself can read
        pool = lambda px: content(px).mean(-2)
        log["content_mean_token_checks"] = map_checks(encode_idx(pool, tr, fit).cpu().numpy(), tr.state[fit],
                                                      encode_idx(pool, va, np.arange(va.n)).cpu().numpy(), va.state)
        print("mean DINOv2 token:", log["content_mean_token_checks"], flush=True)
    with torch.no_grad():
        ids = np.arange(va.n)
        cv, gv = [], []
        for i in range(0, va.n, 256):
            px = torch.from_numpy(va.pick(ids[i:i + 256])).cuda()
            c, g = m.units(content(px), geo.encode(px).float())
            cv.append(c.half())
            gv.append(g)
        cv, gv = torch.cat(cv), torch.cat(gv)
    data = Windows(tr, H, a.batch, a.seed + 1000 + start)
    print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f} M parameters, {m.n} tokens per state", flush=True)

    def save(step):
        tmp = ck / f"{a.tag}.tmp"
        torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), step=step, cfg=m.cfg, geometry=a.geometry), tmp)
        tmp.replace(full)
        half = {k: v.half() if v.is_floating_point() and v.ndim else v for k, v in m.state_dict().items()}
        torch.save(dict(model=half, step=step, cfg=m.cfg, geometry=a.geometry, args=vars(a)), ck / f"{a.tag}_fp16.pt")

    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        for q in opt.param_groups:                              # constant, with a warm-up and a linear decay over the last 10 %
            q["lr"] = a.lr * min(1.0, step / a.warmup, (a.steps - step + 1) / (0.1 * a.steps))
        px, act = data.next()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            g = geo.encode(px)
        c, g = m.units(content(px), g.float())
        with torch.autocast("cuda", torch.bfloat16):
            pc, pg = m(c[:, :-1], g[:, :-1], act)
        lc, lg = (pc.float() - c[:, 1:]).pow(2).mean(), (pg.float() - g[:, 1:]).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        (lc + lg).backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1:
            rec = dict(step=step, content=lc.item(), geometry=lg.item())
            log["train_log"].append(rec)
            if not np.isfinite(rec["content"] + rec["geometry"]):
                raise SystemExit(f"loss is not finite at step {step}")
            if step % 500 == 0 or step == 1:
                print(f"step {step}  content {rec['content']:.4f}  geometry {rec['geometry']:.4f}  {(step - start) / (time.time() - t0):.1f} it/s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ev = dict(step=step, minutes=(time.time() - t0) / 60, **evaluate(m, cv, gv, va))
            log["evals"].append(ev)
            log["status"] = "done" if step == a.steps else "running"
            print("EVAL " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in ev.items()), flush=True)
            (rs / f"{a.tag}.json").write_text(json.dumps(log, indent=1))
            save(step)
    print(f"END {a.tag}: {(time.time() - t0) / 60:.0f} min, peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
