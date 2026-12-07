"""The maze VAE (docs/design/vae_design.html, agreed 7 Dec 2026).

A maze = the points of its places: each place's exemplar latent (place_maps.py: PlaceGraph per maze from 200 real
episodes, long_f05) in one shared 32-number SVD view (s2view.npz, from training latents). Links are not stored: each
point is linked to its LINK_K nearest points (distance_check: AUC 0.88, k = 4 gives precision 0.60, recall 0.51).

Training: "seen" = the places that a random 1-20 of the maze's real episodes visited (what an agent's first steps show).
  encoder: per-point layer + attention over the seen set + attention pooling -> mean, spread of z (Z numbers)
  decoder: z -> N slots, each 32 numbers + "is there"
  loss: slots matched one-to-one to ALL the maze's points (Hungarian, squared distance) + "is there" (BCE) + beta * KL
Mazes 0-269 of train300 train, 270-299 watch the loss; the held-out test200 mazes are only for eval.

Eval on held-out mazes, from a partial view (r episodes seen): the completion's points matched to the true points ->
error of the unseen points (vs the nearest training maze, a strong baseline: the training maze whose points fit the seen
ones best), and the links (k nearest) of the completed map vs the true place graph's links, on links touching unseen places.

python experiments/pointmaze_ts/generator/maze_vae.py train
python experiments/pointmaze_ts/generator/maze_vae.py eval
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.pointmaze_ts.generator.maze_generator import DATA, OUT

N_SLOTS, D, LINK_K = 96, 32, 4


def load(split):
    S = np.load(DATA / "s2view.npz"); PM = pickle.load(open(DATA / f"place_maps_{split}.pkl", "rb"))
    for pm in PM:
        pm["pts"] = ((pm["exemplar"].astype(np.float32) - S["mean"]) @ S["proj"].T).astype(np.float32)
        n0 = pm["n0"]; pm["links"] = (n0 + n0.T) > 0; np.fill_diagonal(pm["links"], False)
    return PM


def seen_set(pm, rng, r=None):
    r = int(rng.integers(1, 21)) if r is None else r
    eps = pm["episodes"][rng.choice(len(pm["episodes"]), size=r, replace=False)]
    return np.unique(eps.ravel())


def knn_links(X, k=LINK_K):
    d = ((X[:, None] - X[None]) ** 2).sum(-1); np.fill_diagonal(d, np.inf); nn = np.argsort(d, 1)[:, :k]
    L = np.zeros((len(X), len(X)), bool); L[np.arange(len(X))[:, None], nn] = True; return L | L.T


def build(Z=24, d=128, heads=4):
    import torch
    import torch.nn as nn

    class VAE(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Sequential(nn.Linear(D, d), nn.GELU(), nn.Linear(d, d))
            s.att = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True), 2)
            s.q = nn.Parameter(torch.randn(1, 1, d) * 0.02); s.pool = nn.MultiheadAttention(d, heads, batch_first=True)
            s.mu, s.lv = nn.Linear(d, Z), nn.Linear(d, Z)
            s.dec = nn.Sequential(nn.Linear(Z, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, N_SLOTS * (D + 1)))

        def encode(s, X, pad):
            h = s.att(s.inp(X), src_key_padding_mask=pad); o, _ = s.pool(s.q.expand(len(X), -1, -1), h, h, key_padding_mask=pad)
            o = o[:, 0]; return s.mu(o), s.lv(o).clamp(-8, 4)

        def decode(s, z):
            y = s.dec(z).view(len(z), N_SLOTS, D + 1); return y[..., :D], y[..., D]
    return VAE()


def batch_of(items, dv):
    import torch
    L = max(len(x) for x in items); X = np.zeros((len(items), L, D), np.float32); pad = np.ones((len(items), L), bool)
    for i, x in enumerate(items):
        X[i, :len(x)] = x; pad[i, :len(x)] = False
    return torch.as_tensor(X, device=dv), torch.as_tensor(pad, device=dv)


def match(P, T):
    """slots P (N, D), true points T (K, D) -> slot index for each true point (Hungarian on squared distance)"""
    c = ((P[:, None] - T[None]) ** 2).sum(-1); r, cidx = linear_sum_assignment(c); out = np.empty(len(T), int); out[cidx] = r; return out


def losses(net, mazes, seens, dv, beta):
    import torch
    import torch.nn.functional as F
    X, pad = batch_of([m["pts"][s] for m, s in zip(mazes, seens)], dv); mu, lv = net.encode(X, pad)
    z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv); P, ex = net.decode(z)
    Pn = P.detach().cpu().numpy(); pos, tgt = [], torch.zeros_like(ex)
    for b, m in enumerate(mazes):
        T = m["pts"]; idx = match(Pn[b], T); tgt[b, idx] = 1.0
        pos.append(((P[b, idx] - torch.as_tensor(T, device=dv)) ** 2).sum(-1).mean())
    lpos = torch.stack(pos).mean(); lex = F.binary_cross_entropy_with_logits(ex, tgt)
    kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(-1)).mean()
    return lpos + lex + beta * kl / D, lpos, lex, kl


def stage_train(a):
    import torch
    torch.manual_seed(0); dv = torch.device("cuda"); rng = np.random.default_rng(0)
    PM = load("train300"); tr, dvm = PM[:270], PM[270:]
    net = build(a.Z).to(dv); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    best, t0, hist = (np.inf, None, 0), time.time(), []
    for s in range(1, a.steps + 1):
        mz = [tr[i] for i in rng.integers(len(tr), size=a.batch)]; sn = [seen_set(m, rng) for m in mz]
        beta = min(1.0, s / a.warm) * a.beta
        loss, lp, le, kl = losses(net, mz, sn, dv, beta)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if s % 500 == 0 or s == a.steps:
            net.eval(); vr = np.random.default_rng(1)
            with torch.no_grad():
                V = [losses(net, dvm, [seen_set(m, vr) for m in dvm], dv, a.beta)[:4] for _ in range(4)]
            net.train(); v = np.mean([[x.item() for x in row] for row in V], 0)
            hist.append(dict(step=s, train=round(loss.item(), 4), dev=round(float(v[0]), 4), dev_pos=round(float(v[1]), 4), dev_kl=round(float(v[3]), 3)))
            if v[0] < best[0]:
                best = (v[0], {k: x.detach().clone() for k, x in net.state_dict().items()}, s)
            print(f"  step {s}: train {loss.item():.3f} (pos {lp.item():.3f})  dev {v[0]:.3f} (pos {v[1]:.3f}, exists {v[2]:.3f}, KL {v[3]:.1f})  {time.time() - t0:.0f} s", flush=True)
    print(f"kept step {best[2]} (dev {best[0]:.3f})", flush=True)
    torch.save(dict(model=best[1], step=best[2], Z=a.Z, hist=hist), DATA / "maze_vae.pt")


def complete(net, seen_pts, dv, K=1, mean=False):
    """seen points (n, D) -> K completed clouds: list of (points (m, D)) with "is there" > 0.5"""
    import torch
    with torch.no_grad():
        X, pad = batch_of([seen_pts], dv); mu, lv = net.encode(X, pad)
        z = mu.expand(K, -1) if mean else mu + torch.randn(K, mu.shape[1], device=dv) * torch.exp(0.5 * lv)
        P, ex = net.decode(z)
    P, keep = P.cpu().numpy(), (torch.sigmoid(ex) > 0.5).cpu().numpy()
    return [P[k][keep[k]] for k in range(K)]


def stage_eval(a):
    import torch
    dv = torch.device("cuda"); ck = torch.load(DATA / "maze_vae.pt", map_location=dv); net = build(ck["Z"]).to(dv); net.load_state_dict(ck["model"]); net.eval()
    TR, TE = load("train300")[:270], [m for m in load("test200") if m["name"].startswith("rand")]
    rng = np.random.default_rng(3); res = {}
    for r in (1, 3, 10, 30):
        E = {k: [] for k in ("vae_unseen_err", "nn_unseen_err", "vae_link_prec", "vae_link_rec", "nn_link_prec", "nn_link_rec", "seen_share", "places_true", "places_vae")}
        for pm in TE:
            s = seen_set(pm, rng, r); T = pm["pts"]; uns = np.setdiff1d(np.arange(len(T)), s)
            if len(uns) == 0:
                continue
            cands = {"vae": np.concatenate([T[s], complete(net, T[s], dv, mean=True)[0]])}
            fit = [np.mean(((T[s][:, None] - m["pts"][None]) ** 2).sum(-1).min(1)) for m in TR]       # nearest training maze to what is seen
            cands["nn"] = np.concatenate([T[s], TR[int(np.argmin(fit))]["pts"]])
            for name, C in cands.items():
                c = ((C[:, None] - T[None]) ** 2).sum(-1); r_, c_ = linear_sum_assignment(c); slot = np.full(len(T), -1); slot[c_] = r_
                miss = slot < 0; slot[miss] = c[:, miss].argmin(0)                         # fewer written points than true places: nearest one
                E[f"{name}_unseen_err"].append(float(np.mean(np.sqrt(c[slot[uns], uns]))))
                Lc = knn_links(C); Lt = pm["links"]; mask = np.zeros_like(Lt); mask[uns, :] = True; mask[:, uns] = True; np.fill_diagonal(mask, False)
                Lm = Lc[slot][:, slot]; tp = (Lm & Lt & mask).sum()
                E[f"{name}_link_prec"].append(tp / max((Lm & mask).sum(), 1)); E[f"{name}_link_rec"].append(tp / max((Lt & mask).sum(), 1))
            E["seen_share"].append(len(s) / len(T)); E["places_true"].append(len(T)); E["places_vae"].append(len(cands["vae"]))
        res[f"{r} episodes seen"] = {k: round(float(np.mean(v)), 4) for k, v in E.items()}
        print(f"{r} episodes seen: {json.dumps(res[f'{r} episodes seen'])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "maze_vae_eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "eval"])
    ap.add_argument("--Z", type=int, default=24)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--warm", type=int, default=5000)
    a = ap.parse_args()
    dict(train=stage_train, eval=stage_eval)[a.stage](a)
