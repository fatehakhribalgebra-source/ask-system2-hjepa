# Copied from experiments/pointmaze_ts/train_hops.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Train level 2 on hops (ask/system2/hop_level.py): 1,900 training mazes, 100 other training mazes to stop, then the 40 unseen mazes once. (4 Dec 2026)
python experiments/pointmaze_ts/train_hops.py -> checkpoints/ts_many/hops.pt, results/pointmaze_ts/explore/hops.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import torch.nn.functional as F

from experiments.pointmaze_ts.dream_maps import DATA
from experiments.pointmaze_ts.many_mazes import Sim
from experiments.pointmaze_ts.play_world import DIRS, HOP, MID, ROOT, Jepa
from ask.system2.hop_level import HopLevel

C = json.loads((ROOT / "results" / "pointmaze_ts" / "explore" / "places.json").read_text())["learned"]; CACHE = ROOT / "data" / "many_mazes" / "hops.npz"; A = [np.repeat(np.clip(HOP * np.array([d, d, -d, -d]), -1, 1), 5, 0) for d in DIRS]


def collect(N, sim, walls, cells, rng, t0):
    """hops to the 4 sides -> z (n, 384), dream (n, 4, 2, 384), landing (n, 4, 384), and for marking: maze, cell, open (n, 4)"""
    o = dict(z=[], d=[], l=[], maze=[], cell=[], open=[]); Hp = N.hop(DIRS); buf = []

    def flush():
        S = np.concatenate([b[0] for b in buf]); L = np.concatenate([b[1] for b in buf]); p = np.concatenate([b[2] for b in buf] + [b[3] for b in buf]); n = len(S); z = N.see(p, np.concatenate([S, L.reshape(-1, 4)])); v = N.vis(z); o["z"].append(v[:n].cpu().numpy().astype(np.float16)); o["l"].append(v[n:].unflatten(0, (n, 4)).cpu().numpy().astype(np.float16))
        with torch.no_grad():
            r = N.roll(z[:n, None].expand(-1, 4, -1, -1, -1).flatten(0, 1), Hp[None].expand(n, -1, -1, -1).flatten(0, 1))[0][:, [1, 3]]
        o["d"].append(r.unflatten(0, (n, 4)).cpu().numpy().astype(np.float16)); buf.clear()
    for i, w in enumerate(walls):
        c = np.argwhere(~w); c = c if cells is None else c[rng.permutation(len(c))[:cells]]; s = np.c_[c + MID + rng.uniform(-0.25, 0.25, (len(c), 2)), rng.normal(0, 0.3, (len(c), 2))]; sim.set_maze(w); L = np.array([[sim.rollout(x, a)[-1] for a in A] for x in s]); buf.append((s, L, np.stack([sim.image(x[:2]) for x in s]), np.stack([sim.image(x[:2]) for x in L.reshape(-1, 4)])))
        o["maze"] += [i] * len(c); o["cell"] += c.tolist(); o["open"] += [[not w[tuple((x + d).astype(int))] for d in DIRS] for x in c]
        if len(buf) == 25:
            flush()
        if (i + 1) % 400 == 0:
            print(f"  {i + 1} mazes {time.time() - t0:.0f}s", flush=True)
    if buf:
        flush()
    return {k: np.concatenate(v) if k in "zdl" else np.array(v) for k, v in o.items()}


def main():
    t0 = time.time(); tr, te = np.load(DATA / "train.npz"), np.load(DATA / "test.npz"); ti = [i for i, n in enumerate(te["names"]) if str(n).startswith("rand")]; rng = np.random.default_rng(1); sim, N = Sim(), Jepa(); dv = N.dv
    if CACHE.exists():
        Q = dict(np.load(CACHE)); T, U = ({k[2:]: v for k, v in Q.items() if k.startswith(p)} for p in ("t_", "u_"))
    else:
        T, U = collect(N, sim, tr["walls"], 8, rng, t0), collect(N, sim, te["walls"][ti], None, rng, t0); np.savez(CACHE, **{f"t_{k}": v for k, v in T.items()}, **{f"u_{k}": v for k, v in U.items()})
    print(f"{len(T['z'])} places x 4 hops in {T['maze'].max() + 1} training mazes, {len(U['z'])} in unseen mazes  {time.time() - t0:.0f}s", flush=True); f = lambda x: torch.as_tensor(x, device=dv).float(); res = {}
    Z, Dm, L = f(T["z"]), f(T["d"]), f(T["l"]); went = (L - Z[:, None]).norm(dim=-1) >= C["border"]; op = U["open"]; wu = (f(U["l"]) - f(U["z"])[:, None]).norm(dim=-1).cpu().numpy() >= C["border"]
    print(f"check: {went.float().mean():.3f} of the training hops went somewhere; unseen mazes: {wu.mean():.3f}, agrees with the true walls in {(wu == op).mean():.3f}", flush=True); assert (wu == op).mean() > 0.8
    a = torch.as_tensor(T["maze"] < 1900, device=dv); ia, iv = torch.nonzero(a)[:, 0], torch.nonzero(~a)[:, 0]; Zu, Du, Lu = f(U["z"]), f(U["d"]), f(U["l"]); op = U["open"]
    for name, dream in (("with level 1's dream", True), ("picture only", False)):
        torch.manual_seed(0); m = HopLevel(dream=dream).to(dv); m.sc.fill_(Z.std()); o = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=0.05); n = 15000; s = torch.optim.lr_scheduler.LambdaLR(o, lambda k: min(1, (k + 1) / 500) * 0.5 * (1 + np.cos(np.pi * k / n))); best = (1e9, None)

        def loss_of(i, j):
            g, l = m(Z[i], j, Dm[i, j]); w = went[i, j].float(); return F.binary_cross_entropy_with_logits(g, w), (((l - L[i, j]) / m.sc).pow(2).mean(-1) * w).sum() / w.sum().clamp(min=1)
        for k in range(1, n + 1):
            i = ia[torch.randint(0, len(ia), (512,), device=dv)]; b, l = loss_of(i, torch.randint(0, 4, (512,), device=dv)); o.zero_grad(); (b + l).backward(); o.step(); s.step()
            if k % 1000 == 0:
                m.eval()
                with torch.no_grad():
                    v = [loss_of(iv, torch.full_like(iv, j)) for j in range(4)]; vb, vl = (float(torch.stack([x[q] for x in v]).mean()) for q in (0, 1))
                if vb + vl < best[0]:
                    best = (vb + vl, {q: x.clone() for q, x in m.state_dict().items()}, k, round(vb, 3), round(vl, 3))
                m.train()
        m.load_state_dict(best[1]); m.eval()
        with torch.no_grad():
            g, l = zip(*[m(Zu, torch.full((len(Zu),), j, device=dv), Du[:, j]) for j in range(4)]); g, l = torch.stack(g, 1).cpu().numpy(), torch.stack(l, 1)
        sure, p = np.abs(g) > np.log(9), 1 / (1 + np.exp(-g)); R = dict(stopped_at=best[2:], sides=int(op.size), right=round(float(((g > 0) == op).mean()), 3), sure=round(float(sure.mean()), 3), sure_but_wrong=round(float(((g > 0) != op)[sure].mean()), 4), bits=round(float(-np.log2(np.where(op, p, 1 - p).clip(1e-6)).mean()), 3))
        rng2 = np.random.default_rng(0); near, kn, ne = [], {x: [] for x in (0.4, 0.5, 0.6)}, {x: [] for x in (0.4, 0.5, 0.6)}                  # where does a side lead? against real pictures of the cells (other pictures than the hop's own landing: the starts of their own hops)
        for q in range(U["maze"].max() + 1):
            r = np.flatnonzero(U["maze"] == q); idx = {tuple(c): i for i, c in enumerate(U["cell"][r])}; D = torch.cdist(l[r].flatten(0, 1), Zu[r]).cpu().numpy().reshape(len(r), 4, len(r))
            for i in range(len(r)):
                for j in range(4):
                    if op[r[i], j]:
                        t = idx[tuple((U["cell"][r[i]] + DIRS[j]).astype(int))]; near.append(D[i, j].argmin() == t)
                        for x in kn:
                            kn[x].append(near[-1] and D[i, j, t] < x * C["usual_hop"]); ne[x].append(np.delete(D[i, j], t).min() >= x * C["usual_hop"])
        R["landing"] = dict(nearest_is_right=round(float(np.mean(near)), 3), **{f"known_{x}": round(float(np.mean(v)), 3) for x, v in kn.items()}, **{f"new_{x}": round(float(np.mean(v)), 3) for x, v in ne.items()}); res[name] = R; print("RESULT", name, json.dumps(R), f"{time.time() - t0:.0f}s", flush=True)
        if dream:
            torch.save(dict(model={q: x.half().cpu() for q, x in m.state_dict().items()}, args=dict(dream=True), learned=C), ROOT / "checkpoints" / "ts_many" / "hops.pt")
        else:
            torch.save(dict(model={q: x.half().cpu() for q, x in m.state_dict().items()}, args=dict(dream=False), learned=C), ROOT / "checkpoints" / "ts_many" / "hops_picture.pt")
    (ROOT / "results" / "pointmaze_ts" / "explore" / "hops.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
