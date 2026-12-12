# Copied from experiments/mouse/train_mouse_l1.py @ mouse-env-2026-12-09 3566c2a (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Level 1 for the mouse world: DINOv2 JEPA trained as in the Content-Geometry paper (Slow SVReg), 9 Dec 2026.

Stage A = the paper's two-stage setting (frozen trunk + trained head; Sec. 5.1 / App. C): frozen DINOv2 ViT-S/14
features (cached by encode_dino.py: CLS + 2x2 patch grid) and the proprio go through a trained MLP head to the latent z
(D = 384). Then exactly the paper's objective, NO stop-gradient:
  pred   || z_hat_{t+1} - z_{t+1} ||^2 with the GATED RESIDUAL predictor  z_hat_{t+1} = z_t + c * f(z_<=t, a_t),
         c per dimension, c0 = 0.1 (paper eq. 3; system2/slow_svreg.GatedResidualPredictor; 8 Dec lacked this)
  reg    lam * SVReg: sliced variance floor, std >= 1 along random directions (eq. 1); two-stage head weight 10
  slow   (1/lam) * slowness of the last 1/8 of z (eq. 2)
Predictor: block-causal transformer, depth 6, 3-state history, 10-d action embedding (paper Table 6).
Optimiser: AdamW 5e-4 (predictor and head), no schedule (paper). Model step = 5 env steps (H-JEPA level 1 frameskip);
the action of one model step = the 5 env actions (5 x 2 = 10 numbers).

Checks on the held-out split every --eval-every steps (system2/slow_svreg map checks):
  xy ridge R2 (content), cost-to-goal rho (latent vs xy distance), jaggedness J along episodes, participation ratio,
  one-step prediction error relative to the latent variance, and the FOOD SIGNAL: z_food = mean latent of train
  frames while eating; AUC of -||z - z_food|| for the eating label on val (1 = the eating state is its own spot).

python experiments/mouse/train_mouse_l1.py --tag l1_a_smoke --max-minutes 3
-> checkpoints/mouse_l1/<tag>.pt, results/mouse/l1/<tag>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np
import torch
import torch.nn as nn

from ask.worldmodel.slow_svreg import (GatedResidualPredictor, cost_to_goal_rho, jaggedness, participation_ratio, ridge_r2,
                                slowness, spectral_floor, svreg)

SKIP, H = 5, 4                      # env steps per model step; states per window (3 history + 1 target)
SPAN = SKIP * (H - 1)               # env steps from the first to the last state of a window
SMALL = ("action", "proprio", "xy", "eating", "eat_phase")


def load_split(d, dv):
    """Features (on the GPU, fp16) + small per-frame arrays + valid window starts of one split."""
    d = ROOT / d
    meta = json.load(open(d / "dino_s14_g2.json"))
    feats = torch.from_numpy(np.load(d / "dino_s14_g2.npy", mmap_mode="r")[:]).to(dv)
    arrs = {k: [] for k in SMALL}
    starts, eps = [], []
    for s, off in zip(meta["shards"], meta["offsets"]):
        with h5py.File(d / s, "r") as h:
            n = int(h.attrs.get("n_frames", len(h["eating"])))
            for k in SMALL:
                arrs[k].append(h[k][:n])
            for o, ln in zip(h["ep_offset"][:], h["ep_len"][:]):
                eps.append((off + o, ln))
                starts.append(off + o + np.arange(ln - SPAN - SKIP))       # actions up to t + SPAN + SKIP - 1 < last
    arrs = {k: np.concatenate(v) for k, v in arrs.items()}
    arrs["action"] = np.nan_to_num(arrs["action"])
    sm = {k: torch.from_numpy(v.astype(np.float32)).to(dv) for k, v in arrs.items()}
    return dict(feats=feats, sm=sm, np=arrs, starts=torch.from_numpy(np.concatenate(starts)).to(dv), eps=eps)


def windows(split, idx):
    """idx: (B,) start frames -> feats (B, H, F), proprio (B, H, 6), actions (B, H-1, SKIP*2)."""
    fi = idx[:, None] + SKIP * torch.arange(H, device=idx.device)
    ai = fi[:, :-1, None] + torch.arange(SKIP, device=idx.device)
    return (split["feats"][fi].float(), split["sm"]["proprio"][fi],
            split["sm"]["action"][ai].flatten(2))


class MouseL1(nn.Module):
    def __init__(self, F_in=1920, P=6, D=384, hidden=2048, c0=0.1):
        super().__init__()
        self.D = D
        self.head = nn.Sequential(nn.LayerNorm(F_in + P), nn.Linear(F_in + P, hidden), nn.GELU(), nn.Linear(hidden, D))
        self.pred = GatedResidualPredictor(D, SKIP * 2, act_emb=10, depth=6, width=384, heads=6, hist=H - 1, c0=c0)

    def encode(self, feats, proprio):
        return self.head(torch.cat([feats, proprio], -1))


def loss_fn(model, f, p, a, lam, beta, k_slow, n_dirs=256, floor="sliced"):
    z = model.encode(f, p)                                       # (B, H, D), no stop-gradient anywhere
    zh = model.pred(z[:, :-1], a)                                # gated residual: z + c * f
    pred = (zh - z[:, 1:]).pow(2).sum(-1).mean()
    zf = z.reshape(-1, model.D)
    if floor == "sliced":                                        # paper eq. 1
        reg = svreg(zf, n_dirs)
    else:                                                        # repo fix of the sliced loophole (kitchen, 1-3 Dec)
        reg = spectral_floor(zf.float(), top=None if floor == "spectral" else int(floor[3:]))
    slow = slowness(z[..., -k_slow:])
    total = pred + lam * reg + beta * slow
    return total, dict(pred=pred.item(), svreg=reg.item(), slow=slow.item(), gate=model.pred.c.abs().mean().item())


@torch.no_grad()
def encode_all(model, split, idx):
    out = []
    for i in range(0, len(idx), 8192):
        j = idx[i:i + 8192]
        out.append(model.encode(split["feats"][j].float(), split["sm"]["proprio"][j]))
    return torch.cat(out)


def auc(score, label):
    r = np.argsort(np.argsort(score)) + 1
    pos = label > 0.5
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


@torch.no_grad()
def evaluate(model, tr, va, dv, n=20000, seed=0):
    model.eval()
    rng = np.random.default_rng(seed)
    Ntr, Nva = len(tr["feats"]), len(va["feats"])
    itr = torch.from_numpy(rng.choice(Ntr, min(n, Ntr), replace=False)).to(dv)
    iva = torch.from_numpy(rng.choice(Nva, min(n, Nva), replace=False)).to(dv)
    ztr, zva = encode_all(model, tr, itr).cpu().numpy(), encode_all(model, va, iva).cpu().numpy()
    xy_tr, xy_va = tr["np"]["xy"][itr.cpu().numpy()], va["np"]["xy"][iva.cpu().numpy()]
    r2 = ridge_r2(ztr, xy_tr, zva, xy_va)
    # food signal: prototype from train frames in the middle of eating
    eat_tr = (tr["np"]["eating"] > 0) & (tr["np"]["eat_phase"] > 0.15)
    ie = np.where(eat_tr)[0]
    ie = torch.from_numpy(rng.choice(ie, min(5000, len(ie)), replace=False)).to(dv)
    zfood = encode_all(model, tr, ie).mean(0).cpu().numpy()
    lab = va["np"]["eating"][iva.cpu().numpy()]
    dist = np.linalg.norm(zva - zfood, axis=1)
    food_auc = auc(-dist, lab)
    thr = 0.5 * (np.median(dist[lab > 0]) + np.median(dist[lab == 0]))
    food_acc = float(((dist < thr) == (lab > 0)).mean())
    # geometry along val episodes (every model step), prediction error on val windows
    Js = []
    for o, ln in va["eps"][:40]:
        idx = torch.arange(o, o + ln, SKIP, device=dv)
        idx = idx[va["sm"]["eating"][idx] == 0]                   # walking only
        Js.append(jaggedness(encode_all(model, va, idx).cpu().numpy()))
    st = va["starts"][torch.randperm(len(va["starts"]), device=dv)[:4096]]
    f, p, a = windows(va, st)
    z = model.encode(f, p)
    zh = model.pred(z[:, :-1], a)
    rel = ((zh - z[:, 1:]).pow(2).sum(-1).mean() / z.reshape(-1, model.D).var(0).sum()).item()
    copy = ((z[:, :-1] - z[:, 1:]).pow(2).sum(-1).mean() / z.reshape(-1, model.D).var(0).sum()).item()
    model.train()
    return dict(xy_r2=float(np.mean(r2)), rho=cost_to_goal_rho(zva, xy_va), J=float(np.nanmedian(Js)),
                PR=participation_ratio(zva), pred_rel=rel, copy_rel=copy, food_auc=food_auc, food_acc=food_acc,
                food_dist_eat=float(np.median(dist[lab > 0])), food_dist_walk=float(np.median(dist[lab == 0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="l1_a")
    ap.add_argument("--train", default="data/mouse/maze0_train")
    ap.add_argument("--val", default="data/mouse/maze0_val")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lam", type=float, default=10.0, help="SVReg weight (paper two-stage head: 10 on mazes)")
    ap.add_argument("--beta", type=float, default=None, help="slowness weight (default 1/lam, paper Table 6)")
    ap.add_argument("--c0", type=float, default=0.1)
    ap.add_argument("--floor", default="sliced", help="sliced (paper eq. 1) | top64 | spectral (repo fix of the "
                    "sliced loophole: one inflated direction lifts every random slice over the floor)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    beta = 1 / a.lam if a.beta is None else a.beta
    torch.manual_seed(a.seed)
    dv = "cuda"
    t0 = time.time()
    tr, va = load_split(a.train, dv), load_split(a.val, dv)
    print(f"train {len(tr['feats'])} frames / {len(tr['starts'])} windows, val {len(va['feats'])} "
          f"(loaded in {time.time() - t0:.0f} s)", flush=True)
    model = MouseL1(c0=a.c0).to(dv)
    k_slow = model.D // 8
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    ck = ROOT / "checkpoints" / "mouse_l1"; ck.mkdir(parents=True, exist_ok=True)
    rs = ROOT / "results" / "mouse" / "l1"; rs.mkdir(parents=True, exist_ok=True)
    log = dict(args=vars(a), evals=[])
    t0, step = time.time(), 0
    while step < a.steps:
        idx = tr["starts"][torch.randint(len(tr["starts"]), (a.batch,), device=dv)]
        f, p, act = windows(tr, idx)
        with torch.autocast("cuda", torch.bfloat16):
            total, parts = loss_fn(model, f, p, act, a.lam, beta, k_slow, floor=a.floor)
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        step += 1
        if step % 200 == 0:
            print(f"step {step}  " + "  ".join(f"{k} {v:.4f}" for k, v in parts.items())
                  + f"  {step / (time.time() - t0):.1f} it/s", flush=True)
        last = a.max_minutes and (time.time() - t0) / 60 > a.max_minutes
        if step % a.eval_every == 0 or step == a.steps or last:
            ev = evaluate(model, tr, va, dv)
            ev.update(step=step, minutes=(time.time() - t0) / 60, **{f"train_{k}": v for k, v in parts.items()})
            log["evals"].append(ev)
            print("EVAL " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in ev.items()), flush=True)
            json.dump(log, open(rs / f"{a.tag}.json", "w"), indent=1)
            torch.save(dict(model=model.state_dict(), args=vars(a), step=step), ck / f"{a.tag}.pt")
        if last:
            break
    print(f"done {step} steps in {(time.time() - t0) / 60:.1f} min -> {ck / (a.tag + '.pt')}")


if __name__ == "__main__":
    main()
