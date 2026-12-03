"""System 2 for the kitchen with changes that can be combined (3 Dec 2026).

A situation is the SET of changes that have happened, so a goal nobody demonstrated can still be written down.
  recognise  z -> which changes have happened (small network on one image)
  plan       to do = in the goal image and not now; next = the one that the demonstrations do before the others still to do
  act        'skill' steering told the CHANGE to make (z, joints, change -> actions), no target image;
             or a remembered image of a demonstration just after that change, for the image steering (steer.py)
Where the changes come from (--source):
  labels     the simulator's seven objects, read from the object positions recorded in the TRAINING demonstrations: a prior
             given by us, not discovered
  dict       the dictionary of permanent jumps (system2/changes.py), no labels
Held-out combinations are left out of everything with --holdout. At test time the agent only gets images and joints.

python experiments/kitchen/change_plan.py --source labels --holdout     -> checkpoints/kitchen/change_labels_ho.pt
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
from torch import nn

from experiments.kitchen.kitchen_world import TASKS, combo_split, done_tasks
from experiments.kitchen.steer import CHUNK, ROOT, load_data
from system2.safe_runtime import apply_limits


class Recogniser(nn.Module):
    def __init__(self, K, dz=1024, width=512, drop=0.2):
        super().__init__()
        self.register_buffer("zs", torch.ones(1))
        self.f = nn.Sequential(nn.LayerNorm(dz), nn.Linear(dz, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, K))

    def forward(self, z):
        return self.f(z / self.zs)


class Skill(nn.Module):
    """(image latent, joints, change to make) -> the next 5 actions"""

    def __init__(self, K, dz=1024, dq=9, width=1024, depth=3, drop=0.2):
        super().__init__()
        for k, n in (("zs", 1), ("qm", dq), ("qs", dq)):
            self.register_buffer(k, torch.ones(n))
        self.zin = nn.Sequential(nn.LayerNorm(dz), nn.Linear(dz, 512), nn.GELU()); self.emb = nn.Embedding(K, 128); self.inp = nn.Linear(512 + dq + 128, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width)) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, CHUNK * 9))

    def forward(self, z, q, k):
        x = self.inp(torch.cat([self.zin(z / self.zs), (q - self.qm) / self.qs, self.emb(k)], -1))
        for f in self.blocks:
            x = x + f(x)
        return self.out(x).unflatten(-1, (CHUNK, 9))


def change_labels(source, Z, M, rows, seed=0):
    """(rows, K) 0/1 'has happened' from the source; a change that happened stays happened in a demonstration"""
    if source == "labels":
        d = done_tasks(M["obs"][rows]); B = np.stack([d[k] for k in TASKS], 1).astype(np.int8); names = list(TASKS)
    else:
        from system2.changes import ChangeDictionary
        h = min((ChangeDictionary(K=10, d_pca=64, seed=seed + s).fit(Z[rows], M["ep"][rows], M["obs"][rows][:, :9]) for s in range(6)), key=lambda h: h.hist[-1]); B = h.done(); names = [f"change {k}" for k in range(h.K)]
    e = M["ep"][rows]
    for x in np.unique(e):
        r = np.flatnonzero(e == x); B[r] = np.maximum.accumulate(B[r], 0)
    return B, names


def fit_net(m, loss_of, n, steps, lr, batch, dv, tag, check=None):
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + np.cos(np.pi * min(1, s / steps)))); acc, t0 = 0.0, time.time(); m.train()
    for s in range(1, steps + 1):
        loss = loss_of(torch.randint(0, n, (batch,), device=dv)); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); acc += loss.detach()
        if s % (steps // 5) == 0:
            m.eval(); print(f"{tag} step {s} loss {acc.item() / (steps // 5):.4f} {check() if check else ''} {time.time() - t0:.0f}s", flush=True); m.train(); acc = 0.0
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["labels", "dict"], default="labels")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--noise", type=float, default=0.3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); apply_limits(); torch.manual_seed(a.seed); dv = torch.device("cuda")
    Z, M = load_data(); Z = np.asarray(Z); ep, sp = M["ep"], M["split"]; combo = combo_split(M)[0]; use = (sp[ep] == "train") & ((combo[ep] == "base") | (not a.holdout)); rows = np.flatnonzero(use)
    B, names = change_labels(a.source, Z, M, rows, seed=100 * a.seed); K = B.shape[1]; e = ep[rows]
    # next change after each moment; order statistics: how often change i comes before change j in a demonstration that has both
    nxt = np.full(len(rows), -1); before = np.zeros((K, K))
    for x in np.unique(e):
        r = np.flatnonzero(e == x); t = {k: int(B[r, k].argmax()) for k in range(K) if B[r[-1], k] and not B[r[0], k]}
        for i in t:
            for j in t:
                before[i, j] += t[i] < t[j]
        for k in sorted(t, key=t.get, reverse=True):
            nxt[r[:t[k]]] = k
    z, q, A = (torch.as_tensor(np.array(v), device=dv).float() for v in (Z[rows], M["obs"][rows][:, :9], M["act"][rows])); b = torch.as_tensor(B, device=dv).float(); zs = z.std()
    # recogniser; checked on demonstrations it never saw, separately for new combinations
    test = {"dev, known": (sp[ep] == "dev") & (combo[ep] == "base"), "new combinations": combo[ep] == "newdev"} if a.holdout else {"dev": sp[ep] == "dev"}
    R = Recogniser(K).to(dv); R.zs.fill_(zs); pos = b.mean(0).clamp(0.02, 0.98)

    def rloss(i):
        x = z[i]; x = x + a.noise * zs * torch.randn_like(x); return nn.functional.binary_cross_entropy_with_logits(R(x), b[i])

    def rcheck():
        if a.source != "labels":
            return ""
        o = {}
        for n, m in test.items():
            r = np.flatnonzero(m)[::3]; d = done_tasks(M["obs"][r]); y = np.stack([d[k] for k in TASKS], 1)
            with torch.no_grad():
                p = (R(torch.as_tensor(Z[r], device=dv)) > 0).cpu().numpy()
            o[n] = dict(all_right=round(float((p == y).all(1).mean()), 3), each=(p == y).mean(0).round(3).tolist())
        rcheck.last = o; return o
    fit_net(R, rloss, len(z), 8000, 3e-4, 512, dv, "recognise", rcheck)
    # skill: moments with a change still to come, 5 actions inside the demonstration
    end = np.r_[e[1:] != e[:-1], True]; left = np.flatnonzero(end)[np.searchsorted(np.unique(e), e)] - np.arange(len(e)); ok = torch.as_tensor(np.flatnonzero((nxt >= 0) & (left >= CHUNK)), device=dv); nx = torch.as_tensor(nxt, device=dv); ar = torch.arange(CHUNK, device=dv)
    S = Skill(K).to(dv); S.zs.fill_(zs); S.qm.copy_(q.mean(0)); S.qs.copy_(q.std(0) + 1e-3)

    def sloss(j):
        i = ok[j]; x = z[i] + a.noise * zs * torch.randn_like(z[i]); y = q[i] + 0.1 * a.noise * S.qs * torch.randn_like(q[i])
        return nn.functional.smooth_l1_loss(S(x, y, nx[i]), A[i[:, None] + ar], beta=0.1)
    fit_net(S, sloss, len(ok), a.steps, 3e-4, 512, dv, "skill")
    name = f"change_{a.source}{'_ho' if a.holdout else ''}{a.tag}"; half = lambda m: {k: v.half().cpu() for k, v in m.state_dict().items()}
    # remembered images: for each change, the row 5 steps after it and the set of changes done before it
    mem = []
    for x in np.unique(e):
        r = np.flatnonzero(e == x)
        for k in range(K):
            if B[r[-1], k] and not B[r[0], k]:
                t = int(B[r, k].argmax()); mem.append((k, int(rows[r[min(len(r) - 1, t + 5)]]), B[r[max(0, t - 1)]].tolist()))
    torch.save(dict(K=K, names=names, rec=half(R), skill=half(S), before=before, mem=mem, args=vars(a)), ROOT / "checkpoints" / "kitchen" / f"{name}.pt")
    (ROOT / "results" / "kitchen" / "goals" / f"{name}.json").write_text(json.dumps(dict(args=vars(a), names=names, recognise=getattr(rcheck, "last", None), before=before.tolist()), indent=1)); print("RESULT", name, getattr(rcheck, "last", ""), flush=True)


class ChangePlan:
    def __init__(self, name, Z, device="cuda"):
        st = torch.load(ROOT / "checkpoints" / "kitchen" / f"change_{name}.pt", map_location="cpu", weights_only=False); self.K, self.names, self.before, self.mem, self.Z, self.dv = st["K"], st["names"], st["before"], st["mem"], Z, device
        f = lambda s: {k: v.float() for k, v in s.items()}
        self.R = Recogniser(self.K); self.R.load_state_dict(f(st["rec"])); self.R.to(device).eval().requires_grad_(False)
        self.S = Skill(self.K); self.S.load_state_dict(f(st["skill"])); self.S.to(device).eval().requires_grad_(False)

    def seen(self, z):
        return torch.sigmoid(self.R(torch.as_tensor(z, device=self.dv).float())).cpu().numpy()

    def new_agent(self):
        return ChangeAgent(self)


class ChangeAgent:
    def __init__(self, g):
        self.g, self.p, self.goal, self.k, self.img, self.trace, self.age, self.fail = g, None, None, None, None, [], 0, np.zeros(g.K)

    def target(self, z, zg):
        g = self.g; s = g.seen(z); self.p = s if self.p is None else 0.5 * self.p + 0.5 * s
        if self.goal is None:
            self.goal = g.seen(zg) > 0.5
        todo = np.flatnonzero(self.goal & (self.p < 0.5)); self.age += 1
        if self.k is not None and self.k in todo and self.age < 30:                       # keep going: 30 looks = 150 env steps
            return self.img, "change"
        if self.k is not None and self.k in todo:
            self.fail[self.k] += 1                                                        # stuck: try another one first
        if not len(todo):
            self.k = self.img = None; return None, "all_done"
        # next: the change that the demonstrations most clearly do before the others still to do; stuck ones wait
        w = [sum((g.before[i, j] + 1) / (g.before[i, j] + g.before[j, i] + 2) for j in todo if j != i) - len(todo) * self.fail[i] for i in todo]
        self.k = int(todo[int(np.argmax(w))]); self.age = 0; self.trace.append(self.k); now = self.p > 0.5
        c = [(sum(x != y for x, y in zip(b, now)), float(((g.Z[r] - z) ** 2).sum()), r) for k, r, b in g.mem if k == self.k]; self.img = min(c)[2]
        return self.img, "change"


if __name__ == "__main__":
    main()
