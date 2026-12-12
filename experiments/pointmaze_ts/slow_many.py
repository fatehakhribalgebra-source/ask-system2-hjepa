# Copied from experiments/pointmaze_ts/slow_many.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Level 2 on the many-maze JEPA: the slow level of 2 Dec trained again, now on 2,000 mazes (4 Dec 2026).

Input: latent of the frozen many-maze JEPA (checkpoints/ts_many/long_f05.pt, 384). Network and loss of train_levels.py: head 384 -> 2048 -> 384, gated
residual predictor over K = 4 model steps (20 env steps), loss = pred + lam * SVReg + (1/lam) * slowness of the last 1/8 (Slow SVReg), no stop-gradient.
Two changes: the predictor also gets the ball's speed at each step (one image does not show it; level 1 gets it too), and --within:
  --within 0   the recipe unchanged: variance floor over the whole batch. 'Slow' can then mean 'which maze is this', which never changes in an episode
  --within 0.5 also a floor on the spread inside each maze, and slowness measured against that spread

Test: the 40 random mazes never trained on. Positions and walls only mark the result. Level 1 = the many-maze JEPA itself.
  where     ball position read from the latent by a small network fitted on training mazes
  way       rank correlation of latent distance with the way round the walls (geometry_unseen.py); 'detour' = pairs whose way is > 1.5 x the straight line
  places    12 k-means places per maze: way from each state to the middle of its place, share further than 2, for latents and for true positions
  predict   20 env steps ahead from one image: position error read from the prediction; level 1 rolled 4 steps, and 'does not move'
python experiments/pointmaze_ts/slow_many.py --within 0.5 -> checkpoints/ts_many/slow_K4_w0.5.pt, results/pointmaze_ts/many_mazes/slow_K4_w0.5.json
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

from experiments.pointmaze_ts.dream_maps import Dreamer
from experiments.pointmaze_ts.train_levels import Level
from experiments.pointmaze_ts.train_many import DATA, Frames, encode
from experiments.pointmaze_ts.ts_world import ROOT
from ask.worldmodel.slow_svreg import participation_ratio, slowness, svreg

H = 0.1                                                             # way_length lives in a script without a main guard
src = (Path(__file__).parent / "geometry_unseen.py").read_text(encoding="utf8")
exec(next(ast.get_source_segment(src, n) for n in ast.parse(src).body if getattr(n, "name", "") == "way_length"))


class SlowMany(Level):
    def __init__(self, K=4, D=384, lam=30.0, within=0.5, hist=5):
        super().__init__(act_dim=K * 10 + 2, D=D, hist=hist, lam=lam, beta=1 / lam); self.K, self.within = K, within

    def loss(self, x, a):
        """x (mazes, episodes, T, 384), a (mazes, episodes, T - 1, act)"""
        z = self.head(x); f = z.flatten(0, 1); pred = (self.pred(f[:, :-1], a.flatten(0, 1)) - f[:, 1:]).pow(2).sum(-1).mean(); reg = svreg(f.flatten(0, 1)); b = z[..., -self.k_slow:]
        if self.within > 0:
            c = z - z.mean((1, 2), keepdim=True); u = F.normalize(torch.randn(self.D, 256, device=z.device), dim=0); s = (c @ u).pow(2).mean((0, 1, 2)).add(1e-6).sqrt(); reg = reg + F.relu(self.within - s).pow(2).mean() / self.within ** 2
            slow = (b[:, :, 1:] - b[:, :, :-1]).pow(2).sum(-1).mean() / (2 * (b - b.mean((1, 2), keepdim=True)).pow(2).sum(-1).mean() + 1e-6)
        else:
            slow = slowness(b.flatten(0, 1))
        return pred + self.lam * reg + self.beta * slow, torch.stack([pred.detach(), reg.detach(), slow.detach()])


def latents(D, fr):
    """(episodes, 20, 384)"""
    E, T = fr.S.shape[:2]; e = torch.arange(E, device=D.dv).repeat_interleave(T); return encode(D.wm, fr, e, torch.arange(T, device=D.dv).repeat(E)).unflatten(0, (E, T))


def reader(z, y, zv, yv, steps=6000):
    torch.manual_seed(0); mu, sd, c, L = z.mean(0), z.std() + 1e-6, y.mean(0), torch.nn.Linear; best = (np.inf, None)
    m = torch.nn.Sequential(L(z.shape[1], 512), torch.nn.GELU(), L(512, 512), torch.nn.GELU(), L(512, 2)).to(z.device); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
    for i in range(1, steps + 1):
        b = torch.randint(0, len(z), (1024,), device=z.device); loss = F.smooth_l1_loss(m((z[b] - mu) / sd) + c, y[b]); o.zero_grad(); loss.backward(); o.step(); s.step()
        if i % 250 == 0:
            with torch.no_grad():
                v = (m((zv - mu) / sd) + c - yv).norm(dim=1).mean().item()
            if v < best[0]:
                best = (v, {k: x.clone() for k, x in m.state_dict().items()})
    m.load_state_dict(best[1]); m.requires_grad_(False); return lambda q: m((q - mu) / sd) + c


def geometry(z, pos, walls, seed=0):
    """z, pos: (mazes, states, .) of one kind of latent -> mean over mazes"""
    rng = np.random.default_rng(seed); G, P = [], []; iu = np.triu_indices(400, 1)
    for m in range(len(walls)):
        s = rng.choice(len(pos[m]), 400, replace=False); way = WAY[m] if m in WAY else WAY.setdefault(m, way_length(walls[m], pos[m][s])); line = np.linalg.norm(pos[m][s][:, None] - pos[m][s][None], axis=-1); v = z[m][s].astype(np.float64)
        d = np.sqrt(np.maximum((v ** 2).sum(1)[:, None] + (v ** 2).sum(1)[None] - 2 * v @ v.T, 0)); w, l, x = way[iu], line[iu], d[iu]; ok = np.isfinite(w) & (l > 0.3); far = ok & (w > 1.5 * l); G.append((spearmanr(x[ok], w[ok])[0], spearmanr(x[far], w[far])[0]))
        lab = KMeans(12, n_init=4, random_state=0).fit_predict(v); far_ = []
        for k in range(12):
            i = np.flatnonzero(lab == k); D_ = np.minimum(way[np.ix_(i, i)], 20); far_.append(D_[D_.sum(1).argmin()])            # way to the member in the middle
        f = np.concatenate(far_); P.append((np.median(f), (f > 2).mean()))
    g, p = np.mean(G, 0), np.mean(P, 0); return dict(way_all=round(float(g[0]), 2), way_detour=round(float(g[1]), 2), place_radius=round(float(p[0]), 2), place_wrong=round(float(p[1]), 3))


WAY = {}


@torch.no_grad()
def test(m, D, tr, te, Ztr, Zte):
    m.eval(); xy = lambda fr: torch.as_tensor(fr.S, device=D.dv).float()[..., :2]; R = {}; rnd = [i for i, n in enumerate(te.names) if str(n).startswith("rand")]; per = len(te.S) // len(te.names); E = torch.as_tensor(np.concatenate([np.arange(i * per, (i + 1) * per) for i in rnd]), device=D.dv)
    walls = np.load(DATA / "test.npz")["walls"][rnd]; pos = te.S[E.cpu().numpy()][..., :2].reshape(len(rnd), -1, 2); K = m.K; a, b = tr.maze < 800, (tr.maze >= 800) & (tr.maze < 900); y = xy(te)[E]
    enc = lambda x: torch.cat([m.encode(q) for q in x.split(1000)]); kinds = {"level 1": (Ztr, Zte[E]), "slow level": (enc(Ztr), enc(Zte[E]))}; z1 = None
    for k, (zt, zu) in kinds.items():
        with torch.enable_grad():
            rd = reader(zt[a].flatten(0, 1), xy(tr)[a].flatten(0, 1), zt[b].flatten(0, 1), xy(tr)[b].flatten(0, 1))
        err = (rd(zu.flatten(0, 1)) - y.flatten(0, 1)).norm(dim=1)
        if k == "level 1":
            h = torch.cat([D.wm.encode(dict(visual=te.images(q, torch.zeros_like(q))[:, None], proprio=te.prop[q, :1]), torch.zeros(len(q), 1, 10, device=D.dv)).float() for q in E.split(128)])
            for t in range(K):
                with torch.autocast("cuda", torch.bfloat16):
                    n = torch.cat([D.wm.predict(torch.cat([q[:, :-1], D.wm.replace_actions_from_z(q[:, -1:].clone(), c)], 1)[:, -D.wm.num_hist:])[:, -1:].float() for q, c in zip(h.split(512), te.act[E, t:t + 1].split(512))])
                # keep the action that was really taken inside the history
                h = torch.cat([h[:, :-1], D.wm.replace_actions_from_z(h[:, -1:].clone(), te.act[E, t:t + 1]), n], 1)[:, -D.wm.num_hist:]
            p = rd(D.vis(h))
        else:
            p = rd(m.pred(zu[:, :1], torch.cat([te.act[E, :K].flatten(1), te.prop[E, 0, 2:]], -1)[:, None])[:, 0])
        e = (p - y[:, K]).norm(dim=1); w = zu.cpu().numpy().reshape(len(rnd), -1, zu.shape[-1])
        R[k] = dict(where_median=round(err.median().item(), 3), where_wrong=round((err > 0.75).float().mean().item(), 3), **geometry(w, pos, walls), PR_in_maze=round(float(np.mean([participation_ratio(q) for q in w])), 1),
                    predict_median=round(e.median().item(), 3), predict_wrong=round((e > 0.75).float().mean().item(), 3))
    R["true positions"] = geometry(pos, pos, walls); R["does not move"] = round((y[:, 0] - y[:, K]).norm(dim=1).median().item(), 3)
    return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--within", type=float, default=0.5); ap.add_argument("--K", type=int, default=4); ap.add_argument("--lam", type=float, default=30.0); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--mazes", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")
    a = ap.parse_args(); name = f"slow_K{a.K}_w{a.within:g}{a.tag}"; t0 = time.time(); D = Dreamer(ROOT / "checkpoints" / "ts_many" / "long_f05.pt"); torch.manual_seed(a.seed); dv, K = D.dv, a.K
    tr, te = Frames("train", D.W), Frames("test", D.W); Ztr, Zte = latents(D, tr), latents(D, te); print(f"[{name}] latents ready {tuple(Ztr.shape)} {time.time() - t0:.0f}s", flush=True)
    n = 20 // K; m = SlowMany(K=K, lam=a.lam, within=a.within, hist=n).to(dv); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + np.cos(np.pi * s / a.steps)))
    hist, acc, every = [], torch.zeros(3, device=dv), a.steps // 10
    for s in range(1, a.steps + 1):
        mz = torch.randint(0, len(tr.names), (a.mazes,), device=dv); e = mz[:, None] * tr.eps + torch.rand(a.mazes, tr.eps, device=dv).argsort(1)[:, :4]; o = torch.randint(0, K, (a.mazes, 4), device=dv); t = o[..., None] + K * torch.arange(n, device=dv)         # 4 episodes of each maze, frames o, o + K, ...
        q = t[..., :-1, None] + torch.arange(K, device=dv); act = torch.cat([tr.act[e[..., None, None], q].flatten(-2), tr.prop[e[..., None], t[..., :-1]][..., 2:]], -1)
        loss, p = m.loss(Ztr[e[..., None], t], act); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); acc += p
        if s % every == 0:
            h = dict(step=s, **{k: round(v, 4) for k, v in zip(("pred", "floor", "slow"), (acc / every).tolist())}); acc.zero_(); hist.append(h); print(h, f"{time.time() - t0:.0f}s", flush=True)
    torch.save(dict(model={k: v.half().cpu() for k, v in m.state_dict().items()}, net=dict(K=K, lam=a.lam, within=a.within, hist=n), args=vars(a)), ROOT / "checkpoints" / "ts_many" / f"{name}.pt")
    R = test(m, D, tr, te, Ztr, Zte); (ROOT / "results" / "pointmaze_ts" / "many_mazes" / f"{name}.json").write_text(json.dumps(dict(args=vars(a), history=hist, test=R, wall_s=round(time.time() - t0)), indent=1))
    for k, v in R.items():
        print("RESULT", name, k, v, flush=True)


if __name__ == "__main__":
    main()
