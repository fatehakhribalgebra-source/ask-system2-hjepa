# Copied from experiments/pointmaze_ts/dream_maps.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Step 1 of the play design (4 Dec 2026): are the many-maze JEPA's dreams of an UNSEEN maze good enough to be hypotheses?

No robot moves and no head h: the many-maze world model (checkpoints/ts_many/long_f05.pt) only imagines.
One question per try: "from cell i, push towards cell j: do I get there?"  push = 0.35 for 10 env steps (2 model steps); in the simulator
the ball moves about 1 cell when j is free and 0.2 when j is a wall.

  local   the model sees the ball standing in cell i (a real image for EVERY free cell; best case, a new maze gives only one)
  chain   the model sees ONE image. It dreams a push to each side, moves on in the dream where the way seems open, and so on
Each try is dreamt M times (start, speed and push vary a little). How far the ball moves in the dream, how much the M dreams differ and how
deep in the chain it is are turned into P(free) by a logistic rule fitted on 100 TRAINING mazes: experience from other mazes of how far a
dream can be trusted. Then the 40 unseen random mazes are dreamt once.

Where the ball is in a latent is read by a small network fitted on 900 other TRAINING mazes with true positions: a measuring tool here, the
agent will need its own places (level 2). The walls of the unseen mazes are only used to mark the dreams.

Marks, per inner cell of a maze (36 cells, the start cell left out of the chain):
  right     the more probable answer is the true one; 'guess' = always say what is more common in training mazes
  bits      mean -log2 P(truth): what is still unknown. 'guess' = the training share of free cells for every cell
  sure      cells with P >= 0.9 for one answer: how many, and how many of them are wrong
python experiments/pointmaze_ts/dream_maps.py -> results/pointmaze_ts/dreams/dream_maps.json, .npz
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from experiments.pointmaze_ts.many_mazes import Sim, patch
from experiments.pointmaze_ts.ts_world import ROOT, World

DATA, OUT = ROOT / "data" / "many_mazes", ROOT / "results" / "pointmaze_ts" / "dreams"
M, PUSH, HOP, GO = 8, 0.35, 0.17, 0.6                                   # dreams per try | push | push-and-brake that moves 1 cell | dreamt move that counts as 'open' while chaining
DIRS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])
inner = lambda c: 1 <= c[0] <= 6 and 1 <= c[1] <= 6
rng = np.random.default_rng(0)


def render(walls, bgs, mid=0.0):
    """ball patches for M starts in every free cell of every maze (before World(): one GL context at a time). mid: where the starts are centred; the true
    middle of a corridor is -0.2 (walls sit 0.2 lower than the cell numbers). dream_maps.json of 4 Dec used 0."""
    sim, out = Sim(), []
    for w, bg in zip(walls, bgs):
        sim.set_maze(w); cells = np.argwhere(~w); P = {}
        for c in map(tuple, cells):
            s = np.c_[np.array(c) + mid + rng.uniform(-0.15, 0.15, (M, 2)), rng.uniform(-0.3, 0.3, (M, 2))]; P[c] = (s.astype(np.float32), [patch(sim.image(x[:2]), bg) for x in s])      # patch() fails if the background is not the stored one
        out.append(P)
    return out


class Dreamer:
    def __init__(self, ckpt):
        self.W = W = World(); self.wm, self.dv = W.wm, W.device
        if ckpt:
            st = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
            for k, m in dict(projector=self.wm.encoder.projector, predictor=self.wm.predictor, action=self.wm.action_encoder, proprio=self.wm.proprio_encoder).items():
                m.load_state_dict({n: x.float() if x.is_floating_point() else x for n, x in st[k].items()})
        self.wm.eval(); f = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.dv); p = W.pre
        self.pm, self.ps, self.am, self.as_ = f(p.proprio_mean), f(p.proprio_std), f(p.action_mean), f(p.action_std)

    @torch.no_grad()
    def see(self, bg, P):
        """one maze, list of (state, patch) -> latent tokens (N, 1, 1, dim), action slot still empty"""
        s = torch.as_tensor(np.stack([x for x, _ in P]), device=self.dv); im = torch.as_tensor(bg, device=self.dv)[None].repeat(len(P), 1, 1, 1)
        for n, (_, ((y, x), c)) in enumerate(P):
            im[n, y:y + c.shape[0], x:x + c.shape[1]] = torch.as_tensor(c.copy(), device=self.dv)
        v = (im.permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5; o = []
        for a in range(0, len(P), 128):
            with torch.autocast("cuda", torch.bfloat16):
                o.append(self.wm.encode(dict(visual=v[a:a + 128, None], proprio=((s[a:a + 128] - self.pm) / self.ps)[:, None]), torch.zeros(len(v[a:a + 128]), 1, 10, device=self.dv)).float())
        return torch.cat(o)

    @torch.no_grad()
    def roll(self, z, acts):
        """z (N, t, 1, dim) history, acts (N, T, 5, 2) raw -> history with T dreamt steps added (last num_hist kept)"""
        A, o = ((acts - self.am) / self.as_).flatten(2), []
        for a in range(0, len(z), 2048):
            h, x = z[a:a + 2048].clone(), A[a:a + 2048]
            for t in range(x.shape[1]):
                with torch.autocast("cuda", torch.bfloat16):
                    h = torch.cat([h[:, :-1], self.wm.replace_actions_from_z(h[:, -1:].clone(), x[:, t:t + 1])], 1)[:, -self.wm.num_hist:]; n = self.wm.predict(h)[:, -1:]
                h = torch.cat([h.float(), n.float()], 1)[:, -self.wm.num_hist:]
            o.append(h)
        return torch.cat(o)

    def vis(self, z):
        return self.wm.visual_only(z[:, -1:]).flatten(1)

    def fit_reader(self):
        """latent -> position, on training mazes 0-799 (stopped on 800-899), as readout_unseen.py"""
        from experiments.pointmaze_ts.train_many import Frames, encode
        fr = Frames("train", self.W); D = []
        for lo, hi in ((0, 800), (800, 900)):
            e = torch.nonzero((fr.maze >= lo) & (fr.maze < hi))[:, 0]; T = fr.S.shape[1]; ee, tt = e.repeat_interleave(T), torch.arange(T, device=self.dv).repeat(len(e)); D += [encode(self.wm, fr, ee, tt), torch.as_tensor(fr.S, device=self.dv).float()[ee, tt, :2]]
        z, y, zv, yv = D; torch.manual_seed(0); mu, sd, c = z.mean(0), z.std() + 1e-6, y.mean(0); L = torch.nn.Linear
        m = torch.nn.Sequential(L(z.shape[1], 512), torch.nn.GELU(), L(512, 512), torch.nn.GELU(), L(512, 2)).to(self.dv); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, 6000); best = (np.inf, None)
        for i in range(1, 6001):
            b = torch.randint(0, len(z), (1024,), device=self.dv); loss = torch.nn.functional.smooth_l1_loss(m((z[b] - mu) / sd) + c, y[b]); o.zero_grad(); loss.backward(); o.step(); s.step()
            if i % 250 == 0:
                with torch.no_grad():
                    v = (m((zv - mu) / sd) + c - yv).norm(dim=1).mean().item()
                if v < best[0]:
                    best = (v, {k: x.clone() for k, x in m.state_dict().items()})
        m.load_state_dict(best[1]); m.requires_grad_(False); self.read = lambda q: m((q - mu) / sd) + c
        print(f"reader: mean position error {best[0]:.3f} on 100 other training mazes", flush=True)

    def tries(self, z):
        """z (n, M, t, 1, dim): push to the 4 sides from n places -> dreamt move along the push, (n, 4) mean and spread over the M dreams"""
        n = len(z); d = torch.as_tensor(DIRS, device=self.dv).float(); g = torch.Generator(device=self.dv).manual_seed(1)
        a = PUSH * d[None, :, None, None, None] + 0.05 * torch.randn(n, 4, M, 2, 5, 2, device=self.dv, generator=g); h = z[:, None].expand(-1, 4, -1, *z.shape[2:]).flatten(0, 2)
        p0 = self.read(self.vis(h)); p1 = self.read(self.vis(self.roll(h, a.flatten(0, 2)))); mv = ((p1 - p0).unflatten(0, (n, 4, M)) * d[None, :, None]).sum(-1)
        return mv.mean(-1).cpu().numpy(), mv.std(-1).cpu().numpy()

    def local(self, bg, P):
        C = list(P); z = self.see(bg, [(s, p) for c in C for s, p in zip(*P[c])]).unflatten(0, (len(C), M)); m, s = self.tries(z)
        return [(tuple(np.add(c, d)), m[i, j], s[i, j], 0) for i, c in enumerate(C) for j, d in enumerate(DIRS) if inner(np.add(c, d))]

    def chain(self, bg, P, start):
        """dream the whole maze from one image"""
        s0, p0 = P[start][0][0], P[start][1][0]; z = self.see(bg, [(s0, p0)])[None].expand(1, M, -1, -1, -1); seen, front, R, depth = {start}, [start], [], 0
        while front:
            m, s = self.tries(z); nxt, take = [], []
            for i, c in enumerate(front):
                for j, d in enumerate(DIRS):
                    n = tuple(int(v) for v in np.add(c, d))
                    if inner(n):
                        R.append((n, m[i, j], s[i, j], depth))
                        if m[i, j] > GO and n not in seen:
                            seen.add(n); nxt.append(n); take.append(i)
            if not nxt:
                break
            h = z[take].flatten(0, 1); tgt = torch.as_tensor(np.array(nxt), device=self.dv).float().repeat_interleave(M, 0)
            a = (HOP * (tgt - self.read(self.vis(h)))).clamp(-1, 1); a = torch.stack([a, a, -a, -a], 1)[:, :, None].expand(-1, -1, 5, -1); g = torch.Generator(device=self.dv).manual_seed(depth)
            z = self.roll(h, a + 0.02 * torch.randn(a.shape, device=self.dv, generator=g)).unflatten(0, (len(nxt), M)); front, depth = nxt, depth + 1
        return R


def feats(r):
    m, s, d = np.array([x[1] for x in r]), np.array([x[2] for x in r]), np.array([x[3] for x in r], float); m = np.clip(m, -1, 2)
    return np.c_[np.ones(len(r)), m, s, np.log1p(d), m * np.log1p(d)]


def fit_rule(X, y, l2=1e-2):
    w = np.zeros(X.shape[1])
    for _ in range(50):                                                 # Newton steps of ridge logistic regression
        p = 1 / (1 + np.exp(-X @ w)); H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(len(w)); w += np.linalg.solve(H, X.T @ (y - p) - l2 * w)
    return w


def cell_map(r, w, base):
    """P(free) of the 36 inner cells: mean log odds of the tries at a cell; cells never tried keep the training share"""
    P, L = np.full((8, 8), base), {}
    for x, l in zip(r, feats(r) @ w):
        L.setdefault(tuple(int(v) for v in x[0]), []).append(l)
    for c, l in L.items():
        P[c] = 1 / (1 + np.exp(-np.clip(np.mean(l), -8, 8)))
    return P, sum(inner(c) for c in L)


def mark(P, walls, skip=None):
    """P (n, 8, 8), walls (n, 8, 8); skip: cell of each maze that is given (the start)"""
    use = np.zeros_like(walls); use[:, 1:7, 1:7] = True
    if skip is not None:
        for i, c in enumerate(skip):
            use[i][c] = False
    p, y = P[use], ~walls[use]; pt = np.where(y, p, 1 - p); sure = np.maximum(p, 1 - p) >= 0.9; conf = np.maximum(p, 1 - p); ok = (p > 0.5) == y; B = [(0.5, 0.7), (0.7, 0.9), (0.9, 0.97), (0.97, 1.01)]
    return dict(cells=int(use.sum()), right=round(float(ok.mean()), 3), free_right=round(float(ok[y].mean()), 3), wall_right=round(float(ok[~y].mean()), 3), bits_per_cell=round(float(-np.log2(pt.clip(1e-6)).mean()), 3), sure=round(float(sure.mean()), 3),
                sure_but_wrong=round(float((~ok)[sure].mean()), 3) if sure.any() else None, perfect_maps=round(float(np.mean([((P[i] > 0.5) == ~walls[i])[use[i]].all() for i in range(len(P))])), 3),
                says_vs_is=[dict(says=f"{a:.2f}-{min(b, 1):.2f}", n=int(((conf >= a) & (conf < b)).sum()), mean_confidence=round(float(conf[(conf >= a) & (conf < b)].mean()), 3) if ((conf >= a) & (conf < b)).any() else None, right=round(float(ok[(conf >= a) & (conf < b)].mean()), 3) if ((conf >= a) & (conf < b)).any() else None) for a, b in B])


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); tr, te = np.load(DATA / "train.npz"), np.load(DATA / "test.npz")
    ci = np.arange(900, 1000); ti = np.array([i for i, n in enumerate(te["names"]) if str(n).startswith("rand")]); cw, tw, cb, tb = tr["walls"][ci], te["walls"][ti], tr["bg"][ci], te["bg"][ti]
    base = float((~tr["walls"][:900, 1:7, 1:7]).mean()); pc, pt = render(cw, cb), render(tw, tb); print(f"{len(ci)} training mazes for the rule, {len(ti)} unseen mazes; {base:.3f} of the inner cells are free  {time.time() - t0:.0f}s", flush=True)
    start = lambda P: list(P)[rng.integers(len(P))]; cs, ts = [[start(P) for _ in range(2)] for P in pc], [[start(P) for _ in range(2)] for P in pt]
    res = dict(guess=mark(np.full(tw.shape, base), tw), models={}); keep = dict(walls=tw, names=te["names"][ti], starts=np.array(ts))
    for name, ck in (("many-maze JEPA", ROOT / "checkpoints" / "ts_many" / "long_f05.pt"), ("released JEPA (one maze)", None)):
        D = Dreamer(ck); D.fit_reader(); R = {}
        for kind, f in (("local", lambda bg, P, s: [D.local(bg, P)]), ("chain", lambda bg, P, s: [D.chain(bg, P, x) for x in s])):
            fit = [f(b, P, s) for b, P, s in zip(cb, pc, cs)]; X = np.concatenate([feats(r) for rs in fit for r in rs]); y = np.concatenate([[float(not w[tuple(x[0])]) for x in r] for rs, w in zip(fit, cw) for r in rs]); w = fit_rule(X, y)
            un = [f(b, P, s) for b, P, s in zip(tb, pt, ts)]; maps = [[cell_map(r, w, base) for r in rs] for rs in un]; P = np.array([m[0] for ms in maps for m in ms]); n = len(maps[0]); W = np.repeat(tw, n, 0)
            skip = [s for ss in ts for s in ss] if kind == "chain" else None; R[kind] = dict(mark(P, W, skip), cells_tried=round(float(np.mean([m[1] for ms in maps for m in ms])), 1), rule=w.round(2).tolist())
            if kind == "chain":                                         # how the quality falls with the number of dreamt hops
                T = [(x[3], (l > 0) == (not wl[tuple(x[0])])) for rs, wl in zip(un, tw) for r in rs for x, l in zip(r, feats(r) @ w)]; R[kind]["right_by_depth"] = {f"{a}-{b - 1}": [sum(a <= d < b for d, _ in T), round(float(np.mean([o for d, o in T if a <= d < b] or [np.nan])), 3)] for a, b in ((0, 1), (1, 2), (2, 4), (4, 7), (7, 30))}
            keep[f"{'many' if ck else 'released'}_{kind}"] = P; print("RESULT", name, kind, json.dumps(R[kind]), f"{time.time() - t0:.0f}s", flush=True)
        res["models"][name] = R; del D; torch.cuda.empty_cache()
    print("RESULT guess", json.dumps(res["guess"]), flush=True)
    (OUT / "dream_maps.json").write_text(json.dumps(res, indent=1)); np.savez_compressed(OUT / "dream_maps.npz", **keep)


if __name__ == "__main__":
    main()
