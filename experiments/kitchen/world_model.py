"""Kitchen world model: an action-conditioned predictor in the latent space of the frozen DINOv2 (3 Dec 2026).

(latent z, 9 joints, the next 5 actions) -> latent and joints 5 env steps (0.4 s) later; longer futures by feeding its own
prediction back. Trained on --roll such steps in a row, on the training demonstrations only, no labels.
  --net vit   the latent is put back on its 8 x 8 grid of DINOv2 patches (the PCA is undone) and a small transformer predicts the
              change of every patch: an object stays in its own place whatever the others do
  --net mlp   the same from the flat 1024 numbers, for comparison

Test on demonstrations never trained on ("known" = dev episodes of known combinations, "new" = the 4 newdev combinations; the 4
newtest combinations are not touched):
  error       squared latent error / that of 'nothing changes', for several horizons
  events      start some steps BEFORE an object is done, imagine with the recorded actions until 5 steps after it: does the
              recogniser (change_plan.py, trained with object labels) see the object done in the imagined latent?
              real = the same on the true image (ceiling); wrong = imagined with the actions of another moment (should be low)
  false alarm the same question for objects that did not change in the window

python experiments/kitchen/world_model.py --net vit --holdout --tag vit_ho
-> checkpoints/kitchen/wm_<tag>.pt, results/kitchen/world_model/wm_<tag>.json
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


class WorldModel(nn.Module):
    def __init__(self, net="vit", width=384, depth=4, heads=6, drop=0.1, dz=1024, dq=9, da=9):
        super().__init__()
        self.kind = net
        for k, n in (("zs", 1), ("ds", 1), ("qm", dq), ("qs", dq), ("dqs", dq)):
            self.register_buffer(k, torch.ones(n))
        if net == "vit":
            p = torch.load(ROOT / "checkpoints" / "kitchen" / "pca_fp16.pt", map_location="cpu", weights_only=True)
            self.register_buffer("V", p["V"].float(), persistent=False); self.register_buffer("mu", p["mu"].float(), persistent=False)
            self.pin, self.ain, self.qin = nn.Linear(384, width), nn.Linear(da, width), nn.Linear(dq, width)
            self.pos = nn.Parameter(0.02 * torch.randn(64 + CHUNK + 1, width))
            layer = nn.TransformerEncoderLayer(width, heads, 4 * width, drop, "gelu", batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
            self.norm, self.pout, self.qout = nn.LayerNorm(width), nn.Linear(width, 384), nn.Linear(width, dq)
        else:
            self.inp = nn.Linear(dz + dq + CHUNK * da, width)
            self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width)) for _ in range(depth))
            self.norm, self.pout, self.qout = nn.LayerNorm(width), nn.Linear(width, dz), nn.Linear(width, dq)
        for f in (self.pout, self.qout):                                   # starts as 'nothing changes'
            nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)

    def forward(self, z, q, a):
        """z (B, 1024), q (B, 9), a (B, 5, 9) -> z, q five env steps later"""
        u = (q - self.qm) / self.qs
        if self.kind == "vit":
            g = (z @ self.V.T + self.mu).unflatten(1, (384, 64)).transpose(1, 2)           # grid() flattens (channels, 8, 8)
            x = torch.cat([self.pin(g), self.ain(a), self.qin(u)[:, None]], 1) + self.pos
            x = self.norm(self.body(x)); d = self.pout(x[:, :64]).float().transpose(1, 2).flatten(1) @ self.V; y = self.qout(x[:, -1]).float()
        else:
            x = self.inp(torch.cat([z / self.zs, u, a.flatten(1)], -1))
            for f in self.blocks:
                x = x + f(x)
            x = self.norm(x); d, y = self.pout(x).float(), self.qout(x).float()
        return z + self.ds * d, q + self.dqs * y

    def roll(self, z, q, A):
        """A (B, H, 5, 9) -> latents (B, H, 1024), joints (B, H, 9)"""
        o = []
        for h in range(A.shape[1]):
            z, q = self(z, q, A[:, h]); o.append((z, q))
        return torch.stack([x[0] for x in o], 1), torch.stack([x[1] for x in o], 1)


def load_wm(tag, device="cuda"):
    st = torch.load(ROOT / "checkpoints" / "kitchen" / f"wm_{tag}.pt", map_location="cpu", weights_only=False)
    m = WorldModel(**st["net"]); m.load_state_dict({k: v.float() for k, v in st["model"].items()})
    return m.to(device).eval().requires_grad_(False)


class Data:
    def __init__(self, dv="cuda"):
        Z, M = load_data(); self.M, self.dv = M, dv; self.Z = torch.as_tensor(np.asarray(Z), device=dv)
        self.Q = torch.as_tensor(M["obs"][:, :9], device=dv).float(); self.A = torch.as_tensor(M["act"], device=dv).float()
        ep = M["ep"]; self.ep = ep; self.end = np.flatnonzero(np.r_[ep[1:] != ep[:-1], True])[np.searchsorted(np.unique(ep), ep)]
        self.combo, self.sp = combo_split(M)[0], M["split"]

    def acts(self, i, H):
        return self.A[i[:, None] + torch.arange(H * CHUNK, device=self.dv)].unflatten(1, (H, CHUNK))

    def starts(self, mask, H):
        return np.flatnonzero(mask & (np.arange(len(self.ep)) + H * CHUNK <= self.end))


@torch.no_grad()
def imagine(m, D, i, H, j=None, batch=512):
    """latents after H model steps from rows i, with the actions recorded at rows j (default: their own)"""
    j = i if j is None else j; o = []
    for a in range(0, len(i), batch):
        x, y = (torch.as_tensor(v[a:a + batch], device=D.dv) for v in (i, j))
        with torch.autocast("cuda", torch.bfloat16):
            z, _ = m.roll(D.Z[x], D.Q[x], D.acts(y, H))
        o.append(z[:, -1].float())
    return torch.cat(o)


def evaluate(m, D, rec, seed=0):
    m.eval(); rng = np.random.default_rng(seed); done = done_tasks(D.M["obs"]); K = list(TASKS); L = np.stack([done[k] for k in K], 1); res = {}
    see = lambda z: (rec(z) > 0).cpu().numpy()
    for name, mask in (("known", (D.sp[D.ep] == "dev") & (D.combo[D.ep] == "base")), ("new", D.combo[D.ep] == "newdev")):
        R = dict(error={}, events={}, false_alarm={})
        for H in (1, 2, 5, 10):
            i = D.starts(mask, H)[::5]; p = imagine(m, D, i, H); x = torch.as_tensor(i, device=D.dv); t = D.Z[x + H * CHUNK]
            w = imagine(m, D, i, H, rng.permutation(i)); base = ((D.Z[x] - t) ** 2).sum()
            R["error"][H * CHUNK] = dict(n=len(i), own=round(float(((p - t) ** 2).sum() / base), 3), wrong_actions=round(float(((w - t) ** 2).sum() / base), 3))
        for lead in (10, 25, 50):
            H = (lead + 5) // CHUNK; S, T = [], []
            for e in np.unique(D.ep[mask]):
                r = np.flatnonzero(D.ep == e)
                for k in range(len(K)):
                    if L[r, k].any() and not L[r[0], k]:
                        s = r[int(L[r, k].argmax())] - lead
                        if s >= r[0] and s + H * CHUNK <= r[-1]:
                            S.append(s); T.append(k)
            S, T = np.array(S), np.array(T); n = np.arange(len(S)); before = see(D.Z[torch.as_tensor(S, device=D.dv)])[n, T]; S, T = S[~before], T[~before]; n = np.arange(len(S))
            j = rng.choice(D.starts(mask, H), len(S)); x = torch.as_tensor(S, device=D.dv)
            own, wrong, real = see(imagine(m, D, S, H))[n, T], see(imagine(m, D, S, H, j))[n, T], see(D.Z[x + H * CHUNK])[n, T]
            R["events"][lead] = dict(n=len(S), real=round(float(real.mean()), 3), imagined=round(float(own.mean()), 3), wrong_actions=round(float(wrong.mean()), 3),
                                     per_object={K[k]: [int((T == k).sum()), round(float(real[T == k].mean()), 2), round(float(own[T == k].mean()), 2)] for k in range(len(K)) if (T == k).any()})
        for H in (3, 6, 11):
            i = D.starts(mask, H)[::5]; p, r0, r1 = see(imagine(m, D, i, H)), see(D.Z[torch.as_tensor(i, device=D.dv)]), see(D.Z[torch.as_tensor(i, device=D.dv) + H * CHUNK])
            quiet = ~r0 & ~np.stack([L[i + s] for s in range(0, H * CHUNK + 1)]).any(0)
            R["false_alarm"][H * CHUNK] = dict(n=int(quiet.sum()), imagined=round(float(p[quiet].mean()), 4), real=round(float(r1[quiet].mean()), 4))
        res[name] = R
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--net", choices=["vit", "mlp"], default="vit")
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--roll", type=int, default=4)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--noise", type=float, default=0.1, help="noise on the first latent, x its overall std")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--rec", default="labels_ho", help="recogniser used to READ the imagined latents in the test")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); apply_limits(); torch.manual_seed(a.seed); np.random.seed(a.seed); dv = torch.device("cuda"); t0 = time.time()
    assert a.holdout, "the test uses the held-out combinations: train without them"
    from experiments.kitchen.change_plan import ChangePlan
    D = Data(dv); rec = ChangePlan(a.rec, None).R
    tr = (D.sp[D.ep] == "train") & (D.combo[D.ep] == "base"); rows = torch.as_tensor(D.starts(tr, a.roll), device=dv)
    net = dict(net=a.net, width=a.width, depth=a.depth, drop=a.drop); m = WorldModel(**net).to(dv)
    m.zs.copy_(D.Z[rows].std().view(1)); m.qm.copy_(D.Q[rows].mean(0)); m.qs.copy_(D.Q[rows].std(0) + 1e-3)
    m.ds.copy_((D.Z[rows + CHUNK] - D.Z[rows]).std().view(1)); m.dqs.copy_((D.Q[rows + CHUNK] - D.Q[rows]).std(0) + 1e-4)
    print(f"{len(rows)} training windows, {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters", flush=True)
    opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps))))
    off = CHUNK * torch.arange(1, a.roll + 1, device=dv); known = D.starts((D.sp[D.ep] == "dev") & (D.combo[D.ep] == "base"), 5)[::5]; hist = []; acc = torch.zeros(2, device=dv); every = max(1, min(2500, a.steps // 2))
    for s in range(1, a.steps + 1):
        i = rows[torch.randint(0, len(rows), (a.batch,), device=dv)]; z = D.Z[i]; z = z + a.noise * m.zs * torch.randn_like(z)
        with torch.autocast("cuda", torch.bfloat16):
            p, q = m.roll(z, D.Q[i], D.acts(i, a.roll))
        lz = ((p.float() - D.Z[i[:, None] + off]) / m.ds).pow(2).mean(); lq = ((q.float() - D.Q[i[:, None] + off]) / m.dqs).pow(2).mean()
        loss = lz + 0.1 * lq; opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); acc += torch.stack([lz.detach(), lq.detach()])
        if s % every == 0:
            m.eval(); x = torch.as_tensor(known, device=dv); t = D.Z[x + 25]; e = ((imagine(m, D, known, 5) - t) ** 2).sum() / ((D.Z[x] - t) ** 2).sum(); m.train()
            H = dict(step=s, train_z=round(acc[0].item() / every, 4), train_q=round(acc[1].item() / every, 4), dev_error_25=round(e.item(), 4)); acc.zero_(); hist.append(H); print(H, f"{time.time() - t0:.0f}s", flush=True)
    torch.save(dict(model={k: v.half().cpu() for k, v in m.state_dict().items()}, net=net, args=vars(a)), ROOT / "checkpoints" / "kitchen" / f"wm_{a.tag}.pt")
    res = evaluate(m, D, rec); o = ROOT / "results" / "kitchen" / "world_model"; o.mkdir(parents=True, exist_ok=True)
    (o / f"wm_{a.tag}.json").write_text(json.dumps(dict(args=vars(a), wall_s=round(time.time() - t0), history=hist, test=res), indent=1))
    for k, R in res.items():
        print(f"RESULT {a.tag} {k}: error {R['error']}", flush=True)
        for l, v in R["events"].items():
            print(f"RESULT {a.tag} {k}: events, start {l} steps before: {v}", flush=True)
        print(f"RESULT {a.tag} {k}: false alarm {R['false_alarm']}", flush=True)


if __name__ == "__main__":
    main()
