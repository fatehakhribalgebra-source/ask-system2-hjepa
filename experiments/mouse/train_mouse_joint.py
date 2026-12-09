"""Mouse world: levels 1-3 trained jointly, H-JEPA layout + Slow SVReg at every level (9 Dec 2026).

Level 1 = the DINOv2 model of train_mouse_l1.py (frozen DINOv2 ViT-S/14 features -> trained head -> z1, D = 384),
warm-started from l1_a_top64 (head + gated residual predictor). Levels 2-3 as H-JEPA (paper eq. 1, App. C; and
experiments/antmaze/joint/train_ant_joint.py of machine 1):
  z(l) = MLP(z(l-1)) on every 2nd lower state (stride 2, window 1)
  a(l) = MacroAction(2 lower ACTION embeddings) -> 4 numbers + LayerNorm -> 10-d. It never sees a latent, so it
         cannot carry the next state (the 8 Dec leak came from latent chunks).
  predictor: GATED RESIDUAL at every level, z_hat = z + c * f(z_<=t, a_<=t), c0 = 0.1 (content-geometry eq. 3)
  loss per level: pred + lam * floor + (1/lam) * slowness(last 1/8)   (no stop-gradient anywhere)
  floor: top-64 spectral (the paper's sliced floor collapsed level 1 here: PR 2.7, food signal lost)
All levels train together; upper losses flow into the level-1 head (H-JEPA end to end). DINOv2 stays frozen (stage A).
One clip = 13 level-1 states (model step 5 env steps, 61 env steps) -> 7 level-2 -> 4 level-3; each level trains on a
random 4-state crop of its stream (3 history, 3 teacher-forced targets), as H-JEPA.

Checks per level on held-out episodes: xy R2 (slow: where), heading R2 (fast: which way it faces), eating AUC by the
nearest-exemplar rule (the food signal), J, PR, pvc = prediction error / "nothing changes" error (< 1: beats copying).

python experiments/mouse/train_mouse_joint.py --tag j_smoke --max-minutes 2 --eval-every 500
-> checkpoints/mouse_joint/<tag>.pt, results/mouse/joint/<tag>.json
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

from experiments.mouse.train_mouse_l1 import MouseL1, auc, load_split
from system2.slow_svreg import (GatedResidualPredictor, jaggedness, participation_ratio, ridge_r2, slowness,
                                spectral_floor, svreg)

SKIP, STRIDE, LEVELS, CROP = 5, 2, 3, 4
N1 = (CROP - 1) * STRIDE ** (LEVELS - 1) + 1      # 13 level-1 states per clip
SPAN = (N1 - 1) * SKIP                            # 60 env steps from the first to the last state
ACT_EMB = 10


class MacroAction(nn.Module):
    """H-JEPA's SequenceEncoder: a chunk of lower ACTION embeddings (B, T, L, A) -> (B, T, 4) + LayerNorm."""

    def __init__(self, inp=ACT_EMB, out=4, d_model=64, max_chunk=STRIDE):
        super().__init__()
        self.step = nn.Linear(inp, d_model)
        self.pos = nn.Parameter(torch.zeros(max_chunk + 1, d_model)); nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, 2, 2 * d_model, 0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 1)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model), nn.Linear(d_model, out))
        self.ln = nn.LayerNorm(out, eps=1e-6)

    def forward(self, x):
        B, T, L, A = x.shape
        h = self.step(x.reshape(B * T, L, A)) + self.pos[1:L + 1]
        h = torch.cat([self.pos[0].expand(B * T, 1, -1), h], 1)
        return self.ln(self.head(self.enc(h)[:, 0])).reshape(B, T, -1)


class Upper(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, 384), nn.GELU(), nn.Linear(384, D))
        self.macro = MacroAction()
        self.act = nn.Linear(4, ACT_EMB)                 # macro-action -> embedding (what the level above pools)
        self.pred = GatedResidualPredictor(D, ACT_EMB, act_emb=ACT_EMB, depth=5, width=224, heads=8, hist=CROP - 1)

    def up(self, z_low, e_low):
        """z_low (B, n, D), e_low (B, n-1, ACT_EMB) lower action embeddings -> z (B, m, D), e (B, m-1, ACT_EMB)."""
        z = self.enc(z_low[:, ::STRIDE])
        m = z.shape[1]
        idx = torch.arange(m - 1, device=z.device)[:, None] * STRIDE + torch.arange(STRIDE, device=z.device)
        return z, self.act(self.macro(e_low[:, idx]))


class Joint(nn.Module):
    def __init__(self, D=384, lam=10.0, beta=None, floor="top64"):
        super().__init__()
        self.l1 = MouseL1(D=D)
        self.ups = nn.ModuleList([Upper(D) for _ in range(LEVELS - 1)])
        self.lam, self.beta, self.floor, self.D, self.k = lam, (1 / lam if beta is None else beta), floor, D, D // 8

    def levels(self, f, p, a):
        """f (B, n, 1920), p (B, n, 6), a (B, n-1, 10) -> lists Z (B, n_l, D), E (B, n_l - 1, ACT_EMB) per level.
        Level 1's action embedding is its predictor's own action layer (A(1) of H-JEPA)."""
        Z, E = [self.l1.encode(f, p)], [self.l1.pred.act(a)]
        for u in self.ups:
            z, e = u.up(Z[-1], E[-1]); Z.append(z); E.append(e)
        return Z, E

    def predict(self, lv, z, e):
        """One-step prediction at level lv (0-based) from states z and the embeddings e of the actions after them."""
        if lv == 0:                                      # level-1 predictor embeds raw actions itself: bypass it
            P = self.l1.pred
            x = P.inp(torch.cat([z, e], -1)) + P.pos[:, :z.shape[1]]
        else:
            P = self.ups[lv - 1].pred
            x = P.inp(torch.cat([z, P.act(e)], -1)) + P.pos[:, :z.shape[1]]
        T = z.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=z.device), 1)
        for blk in P.blocks:
            x = blk(x, mask)
        return z + P.c * P.out(P.norm(x))

    def reg(self, z):
        zf = z.reshape(-1, self.D).float()
        return svreg(zf) if self.floor == "sliced" else spectral_floor(zf, top=int(self.floor[3:]))

    def loss(self, f, p, a):
        Z, E = self.levels(f, p, a)
        total, logs = 0.0, {}
        for lv, (z, e) in enumerate(zip(Z, E)):
            s = int(torch.randint(0, z.shape[1] - CROP + 1, ()))
            zc, ec = z[:, s:s + CROP], e[:, s:s + CROP - 1]
            zh = self.predict(lv, zc[:, :-1], ec)
            pred = (zh - zc[:, 1:]).pow(2).sum(-1).mean()
            reg = self.reg(zc)
            slow = slowness(zc[..., -self.k:])
            total = total + pred + self.lam * reg + self.beta * slow
            copy = (zc[:, :-1] - zc[:, 1:]).pow(2).sum(-1).mean().detach()
            logs.update({f"l{lv + 1}_pred": pred.item(), f"l{lv + 1}_reg": reg.item(),
                         f"l{lv + 1}_pvc": (pred / (copy + 1e-9)).item()})
        return total, logs


def clips(split, idx):
    """Start frames (B,) -> features (B, 13, 1920), proprio (B, 13, 6), actions (B, 12, 10)."""
    fi = idx[:, None] + SKIP * torch.arange(N1, device=idx.device)
    ai = fi[:, :-1, None] + torch.arange(SKIP, device=idx.device)
    return split["feats"][fi].float(), split["sm"]["proprio"][fi], split["sm"]["action"][ai].flatten(2)


def clip_starts(split, dv):
    st = [o + np.arange(ln - SPAN - SKIP) for o, ln in split["eps"]]
    return torch.from_numpy(np.concatenate(st)).to(dv)


@torch.no_grad()
def evaluate(model, tr, va, dv, n_eps=60, seed=0):
    """Whole val episodes (non-overlapping clips chained): per level xy / heading R2, eating AUC, J, PR, pvc."""
    model.eval()
    rng = np.random.default_rng(seed)

    def encode_eps(split, eps):
        out = []
        for o, ln in eps:
            n = (ln - SKIP) // SKIP                       # level-1 states of the whole episode, 1 per model step
            n = ((n - 1) // STRIDE ** (LEVELS - 1)) * STRIDE ** (LEVELS - 1) + 1
            fi = o + SKIP * torch.arange(n, device=dv)
            ai = fi[:-1, None] + torch.arange(SKIP, device=dv)
            Z, E = model.levels(split["feats"][fi].float()[None], split["sm"]["proprio"][fi][None],
                                split["sm"]["action"][ai].flatten(1)[None])
            out.append(([z[0].float() for z in Z], [e[0].float() for e in E], fi.cpu().numpy()))
        return out

    fit = encode_eps(tr, [tr["eps"][i] for i in rng.choice(len(tr["eps"]), n_eps * 2, replace=False)])
    test = encode_eps(va, va["eps"][:n_eps])
    res = {}
    for lv in range(LEVELS):
        s = STRIDE ** lv

        def gather(enc, split):
            z = np.concatenate([Z[lv].cpu().numpy() for Z, _, _ in enc])
            fi = np.concatenate([f[::s][:len(Z[lv])] for Z, _, f in enc])
            yaw = split["np"]["proprio"][fi][:, :2]
            return z, split["np"]["xy"][fi], yaw, split["np"]["eating"][fi], split["np"]["eat_phase"][fi]
        zf, xyf, yawf, eatf, phf = gather(fit, tr)
        zt, xyt, yawt, eatt, pht = gather(test, va)
        bf, bw = torch.from_numpy(zf[(eatf > 0) & (phf > 0.15)]).to(dv), torch.from_numpy(zf[eatf == 0]).to(dv)
        Zt = torch.from_numpy(zt).to(dv)
        sc = (torch.cdist(Zt, bw).min(1).values - torch.cdist(Zt, bf).min(1).values).cpu().numpy() if len(bf) else np.zeros(len(zt))
        pe, ce = [], []
        for Z, E, _ in test:
            z, e = Z[lv], E[lv]
            n = len(z) - CROP + 1
            if n < 1:
                continue
            idx = torch.arange(n, device=dv)[:, None] + torch.arange(CROP, device=dv)
            zz, ee = z[idx], e[idx[:, :-1]]
            zh = model.predict(lv, zz[:, :-1], ee)[:, -1]
            pe.append((zh - zz[:, -1]).pow(2).sum(-1)); ce.append((zz[:, -2] - zz[:, -1]).pow(2).sum(-1))
        res[f"z{lv + 1}"] = dict(
            xy_r2=round(float(ridge_r2(zf, xyf, zt, xyt).mean()), 3),
            heading_r2=round(float(ridge_r2(zf, yawf, zt, yawt).mean()), 3),
            food_auc=round(auc(sc, eatt), 3),
            food_auc_started=round(auc(sc[(eatt == 0) | (pht > 0.15)], eatt[(eatt == 0) | (pht > 0.15)]), 3),
            J=round(float(np.nanmedian([jaggedness(Z[lv].cpu().numpy()) for Z, _, _ in test])), 3),
            PR=round(participation_ratio(zt), 1),
            pvc=round((torch.cat(pe).mean() / torch.cat(ce).mean()).item(), 4))
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="j_a")
    ap.add_argument("--init", default="checkpoints/mouse_l1/l1_a_top64.pt", help="level-1 warm start ('' = scratch)")
    ap.add_argument("--train", default="data/mouse/maze0_train")
    ap.add_argument("--val", default="data/mouse/maze0_val")
    ap.add_argument("--batch", type=int, default=128, help="clips (H-JEPA: 128)")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--lr1", type=float, default=1e-4, help="level 1 (warm-started)")
    ap.add_argument("--lr-up", type=float, default=5e-4, help="levels 2-3 (paper: 5e-4 predictor)")
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--floor", default="top64")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dv = "cuda"
    tr, va = load_split(a.train, dv), load_split(a.val, dv)
    starts = clip_starts(tr, dv)
    model = Joint(lam=a.lam, floor=a.floor).to(dv)
    if a.init:
        model.l1.load_state_dict(torch.load(ROOT / a.init, map_location=dv)["model"])
        print(f"level 1 warm start: {a.init}", flush=True)
    opt = torch.optim.AdamW([dict(params=model.l1.parameters(), lr=a.lr1),
                             dict(params=model.ups.parameters(), lr=a.lr_up)])
    ck = ROOT / "checkpoints" / "mouse_joint"; ck.mkdir(parents=True, exist_ok=True)
    rs = ROOT / "results" / "mouse" / "joint"; rs.mkdir(parents=True, exist_ok=True)
    log = dict(args=vars(a), evals=[])
    ev = evaluate(model, tr, va, dv)
    log["evals"].append(dict(step=0, **ev))
    print("EVAL step 0 " + json.dumps(ev), flush=True)
    t0, step = time.time(), 0
    while step < a.steps:
        f, p, act = clips(tr, starts[torch.randint(len(starts), (a.batch,), device=dv)])
        with torch.autocast("cuda", torch.bfloat16):
            total, parts = model.loss(f, p, act)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 250 == 0:
            print(f"step {step}  " + "  ".join(f"{k} {v:.4f}" for k, v in parts.items())
                  + f"  {step / (time.time() - t0):.1f} it/s", flush=True)
        last = a.max_minutes and (time.time() - t0) / 60 > a.max_minutes
        if step % a.eval_every == 0 or step == a.steps or last:
            ev = evaluate(model, tr, va, dv)
            log["evals"].append(dict(step=step, minutes=round((time.time() - t0) / 60, 1), **ev, train=parts))
            print(f"EVAL step {step} " + json.dumps(ev), flush=True)
            json.dump(log, open(rs / f"{a.tag}.json", "w"), indent=1)
            torch.save(dict(model=model.state_dict(), args=vars(a), step=step), ck / f"{a.tag}.pt")
        if last:
            break
    print(f"done {step} steps in {(time.time() - t0) / 60:.1f} min -> {ck / (a.tag + '.pt')}")


if __name__ == "__main__":
    main()
