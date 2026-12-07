"""Explore an unseen maze with the maze VAE used exactly as active inference uses a generative model (user, 7 Dec):
no sampled hypotheses; the posterior over z in closed form by the Laplace approximation.

Generative model:  p(z) = N(0, I);  p(o | z) = N(o; g(z), sigma^2 I), g = the VAE decoder (z -> the maze's points)
Perception:        F(mu) = 1/2 |mu|^2 + sum_i |m_i - g_slot(i)(mu)|^2 / (2 sigma^2) - sum_i ln sigma(exists_slot(i))
                   (m_i = remembered places, matched one-to-one to decoded slots); mu starts at the encoder's mean and
                   follows gradient steps on F; Sigma^-1 = I + J_m^T J_m / sigma^2 (Laplace; J_m = d g_matched / dz, autograd)
Outcome at x:      o_x = place x and its LINK_K nearest decoded places (what the agent would see there);
                   q(o_x) = N(g_x(mu), J_x Sigma J_x^T + sigma^2 I)
Information gain:  I(z; o_x) = 1/2 ln det(I + Sigma J_x^T J_x / sigma^2)   (Sylvester; exact for the linearised model)
Choice:            G(x) = risk(x) - I(z; o_x) + travel * distance; risk = 0 (no goal, only exploring); P(x) ~ exp(-gamma G)
Sure:              every reachable x has I < EPS: nothing left to learn; posterior entropy 1/2 ln det(2 pi e Sigma) reported
Steering:          H-JEPA (MPC, every step scored) to the REAL exemplar latent (training mazes' places) nearest the chosen
                   decoded point: H-JEPA reaches real encodings, not made-up ones (19 Nov; explore_vae.py, 7 Dec).
sigma^2:           the decoder's error per number on held-back training mazes (maze_vae.pt history: dev position / 32).

Who chooses among the same candidates, steering the same way: random, nearest, aif. Same mazes and starts.
Scored as explore_vae.py, plus the posterior entropy and the largest information gain left.

python experiments/pointmaze_ts/generator/explore_aif_vae.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.pointmaze_ts.generator.maze_generator import DATA, MID, OUT, test_mazes
from experiments.pointmaze_ts.generator.maze_vae import LINK_K, build, knn_links, load

WHO = ("random", "nearest", "aif")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=30)
    ap.add_argument("--checks", default="0,5,10,20,30")
    ap.add_argument("--reach", type=float, default=2.5)
    ap.add_argument("--travel", type=float, default=0.02)
    ap.add_argument("--gamma", type=float, default=16.0)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--fit-steps", type=int, default=60)
    ap.add_argument("--looks", type=int, default=6)
    ap.add_argument("--opt-steps", type=int, default=30)
    ap.add_argument("--starts", type=int, default=2)
    a = ap.parse_args(); checks = [int(x) for x in a.checks.split(",")]
    import torch
    from torch.func import jacfwd, vmap
    from experiments.pointmaze_ts.many_mazes import Sim
    from experiments.pointmaze_ts.play_world import Body, Jepa
    names, walls_all = test_mazes("random"); TE = {m["name"]: m for m in load("test200")}
    sel = [i for i, nm in enumerate(names) if nm.startswith("rand") and nm in TE]; walls = [walls_all[i] for i in sel]; truth = [TE[names[i]] for i in sel]
    TR = load("train300")[:270]
    RHO = float(np.median(np.concatenate([np.sort(((m["pts"][:, None] - m["pts"][None]) ** 2).sum(-1), 1)[:, 1] ** 0.5 for m in TR[:50]])))
    EXP = np.concatenate([m["pts"] for m in TR]); EXL = np.concatenate([m["exemplar"].astype(np.float32) for m in TR])   # real exemplars: view, latent
    rng = np.random.default_rng(0)
    starts = [(m, tuple(np.argwhere(~walls[m])[rng.integers((~walls[m]).sum())])) for m in range(len(walls)) for _ in range(a.starts)]
    agents = [(w, m, c) for w in WHO for m, c in starts]; n = len(agents)
    sim = Sim(); B = Body([walls[m] for _, m, _ in agents], [np.r_[np.array(c) + MID, 0.0, 0.0] for _, _, c in agents], sim)
    Jp = Jepa("long_f05"); dv = Jp.dv
    S = np.load(DATA / "s2view.npz"); mean, proj = S["mean"], S["proj"]; view = lambda v: (v - mean) @ proj.T
    ck = torch.load(DATA / "maze_vae.pt", map_location=dv); net = build(ck["Z"]).to(dv); net.load_state_dict(ck["model"]); net.eval()
    for p_ in net.parameters():
        p_.requires_grad_(False)
    dev_pos = [h["dev_pos"] for h in ck["hist"] if h["step"] == ck["step"]][0]; SIG2 = dev_pos / 32.0; Z = int(ck["Z"])
    print(f"RHO {RHO:.3f}, sigma^2 {SIG2:.3f} (decoder error per number on held-back mazes), z {Z}", flush=True)
    g_one = lambda z: net.decode(z[None])[0][0]                                             # z (Z,) -> slots (N, 32)
    _jac = vmap(jacfwd(g_one))                                                              # forward mode: Z = 24 tangents, not 3,072 outputs
    jac = lambda mu: torch.cat([_jac(mu[c:c + 32]) for c in range(0, len(mu), 32)])           # (n, Z) -> (n, N, 32, Z), in chunks

    def look():
        pics = B.pictures(range(n)); assert pics.std() > 5, "black frames"
        z = Jp.see(pics, B.x); return z, Jp.vis(z).cpu().numpy()

    mem = [np.zeros((0, 32), np.float32) for _ in range(n)]
    def remember(i, v):
        y = view(v)
        if len(mem[i]) and np.sqrt(((mem[i] - y) ** 2).sum(1)).min() < RHO:
            return int(np.sqrt(((mem[i] - y) ** 2).sum(1)).argmin())
        mem[i] = np.vstack([mem[i], y[None]]); return len(mem[i]) - 1

    def perceive():
        """mu* by gradient steps on F from the encoder's mean; Sigma by Laplace; returns mu, Sigma, slots, exists, matches"""
        from experiments.pointmaze_ts.generator.maze_vae import batch_of
        X, pad = batch_of(mem, dv)
        with torch.no_grad():
            mu0, _ = net.encode(X, pad)
        z = mu0.clone().requires_grad_(True); opt = torch.optim.Adam([z], 0.05); M = torch.as_tensor(np.zeros((n, X.shape[1]), np.int64), device=dv)
        for s in range(a.fit_steps):
            P, ex = net.decode(z)
            if s % 10 == 0:
                Pn = P.detach().cpu().numpy(); Mi = np.zeros((n, X.shape[1]), np.int64)
                for i in range(n):
                    c = ((mem[i][:, None] - Pn[i][None]) ** 2).sum(-1); r_, c_ = linear_sum_assignment(c); Mi[i, r_] = c_
                M = torch.as_tensor(Mi, device=dv)
            Pm = torch.gather(P, 1, M[..., None].expand(-1, -1, 32)); em = torch.gather(ex, 1, M)
            fit = (((Pm - X) ** 2).sum(-1) / (2 * SIG2) - torch.nn.functional.logsigmoid(em)) * (~pad)
            F = 0.5 * (z ** 2).sum() + fit.sum(); opt.zero_grad(); F.backward(); opt.step()
        mu = z.detach()
        with torch.no_grad():
            P, ex = net.decode(mu)
        J = jac(mu)                                                                          # (n, N, 32, Z)
        Sig = []
        for i in range(n):
            Jm = J[i, M[i, :len(mem[i])]].reshape(-1, Z); Sig.append(torch.linalg.inv(torch.eye(Z, device=dv) + Jm.T @ Jm / SIG2))
        return mu, torch.stack(Sig), P.cpu().numpy(), (torch.sigmoid(ex) > 0.5).cpu().numpy(), M.cpu().numpy(), J

    def candidates(i, P, ex, M, J, Sig, here):
        on = np.flatnonzero(ex[i]); used = set(M[i, :len(mem[i])].tolist()); cand = [k for k in on if k not in used]
        if not cand:
            return [], np.zeros(0), np.zeros(0)
        Pc = P[i][cand]; dm = np.sqrt(((Pc[:, None] - mem[i][None]) ** 2).sum(-1)).min(1); dh = np.sqrt(((Pc - mem[i][here]) ** 2).sum(1))
        keep = (dm > RHO) & (dh < a.reach * RHO); cand = [c for c, k in zip(cand, keep) if k]
        if not cand:
            return [], np.zeros(0), np.zeros(0)
        info = []
        Pon = P[i][on]
        for k in cand:                                                                       # o_x = x and its LINK_K nearest decoded places
            nb = on[np.argsort(((Pon - P[i][k]) ** 2).sum(1))[: LINK_K + 1]]; Jx = J[i, nb].reshape(-1, Z)
            info.append(0.5 * torch.logdet(torch.eye(Z, device=dv) + Sig[i] @ (Jx.T @ Jx) / SIG2).item())
        return cand, np.array(info), dh[keep] / RHO

    def score(t, mu, Sig, P, ex, M, J, stopped, here):
        res = {}
        for w in WHO:
            q = [i for i, (ww, _m, _c) in enumerate(agents) if ww == w]; R = {k: [] for k in ("visited", "map_err", "link_prec", "link_rec", "post_entropy", "max_info", "places_in_memory")}
            for i in q:
                T = truth[agents[i][1]]["pts"]; Lt = truth[agents[i][1]]["links"]
                seen = np.sqrt(((T[:, None] - mem[i][None]) ** 2).sum(-1)).min(1) < RHO; uns = np.flatnonzero(~seen)
                R["visited"].append(seen.mean()); R["places_in_memory"].append(len(mem[i]))
                Dp = P[i][ex[i]]; Dp = Dp[np.sqrt(((Dp[:, None] - mem[i][None]) ** 2).sum(-1)).min(1) > RHO] if len(Dp) else Dp
                Mp = np.vstack([mem[i], Dp]) if len(Dp) else mem[i]
                c = ((Mp[:, None] - T[None]) ** 2).sum(-1); r_, c_ = linear_sum_assignment(c); slot = np.full(len(T), -1); slot[c_] = r_
                miss = slot < 0; slot[miss] = c[:, miss].argmin(0)
                if len(uns):
                    R["map_err"].append(float(np.mean(np.sqrt(c[slot[uns], uns]))))
                    Lm = knn_links(Mp)[slot][:, slot]; mk = np.zeros_like(Lt); mk[uns] = True; mk[:, uns] = True; np.fill_diagonal(mk, False)
                    tp = (Lm & Lt & mk).sum(); R["link_prec"].append(tp / max((Lm & mk).sum(), 1)); R["link_rec"].append(tp / max((Lt & mk).sum(), 1))
                R["post_entropy"].append(0.5 * torch.logdet(2 * np.pi * np.e * Sig[i]).item())
                _c, info, _d = candidates(i, P, ex, M, J, Sig, here[i]); R["max_info"].append(float(info.max()) if len(info) else 0.0)
            res[w] = {k: round(float(np.mean(v)), 4) for k, v in R.items() if v} | dict(stopped=round(float(np.mean([stopped[i] for i in q])), 3))
            print(f"  t={t:2d} {w:8s} {json.dumps(res[w])}", flush=True)
        return res

    z, v = look(); here = [remember(i, v[i]) for i in range(n)]; stopped = np.zeros(n, bool); out = {}; t0 = time.time()
    exl = torch.as_tensor(EXL, device=dv)
    for t in range(0, a.tries + 1):
        mu, Sig, P, ex, M, J = perceive()
        if t in checks:
            out[t] = score(t, mu, Sig, P, ex, M, J, stopped, here); print(f"  ({time.time() - t0:.0f} s)", flush=True)
        if t == a.tries:
            break
        targets = torch.empty((n, 384), device=dv)
        for i, (w, _m, _c) in enumerate(agents):
            cand, info, d = candidates(i, P, ex, M, J, Sig, here[i])
            if not cand:
                x = mem[i][here[i]]
            else:
                if w == "random":
                    k = int(rng.integers(len(cand)))
                elif w == "nearest":
                    k = int(d.argmin())
                else:
                    if info.max() < a.eps:
                        stopped[i] = True                                                   # sure: no move can teach anything more
                    Gx = -info + a.travel * d; pr = np.exp(-a.gamma * (Gx - Gx.min())); pr /= pr.sum(); k = int(rng.choice(len(cand), p=pr))
                x = P[i][cand[k]]
            targets[i] = exl[int(((EXP - x) ** 2).sum(1).argmin())]                         # the nearest REAL exemplar
        memo = None
        for _ in range(a.looks):
            acts, memo = Jp.steer(z, targets, memo, steps=a.opt_steps, mode="all")
            for i in range(n):
                if not stopped[i]:
                    B.step(i, acts[i])
            z, v = look()
            for i in range(n):
                here[i] = remember(i, v[i])
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "explore_aif_vae.json").write_text(json.dumps(dict(args=vars(a), RHO=RHO, sigma2=SIG2, mazes=len(sel), result=out), indent=1))


if __name__ == "__main__":
    main()
