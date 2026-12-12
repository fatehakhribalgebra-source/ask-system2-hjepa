# Copied from experiments/antmaze/joint/train_ant_joint.py @ antmaze-resnet-2026-12-09 2356bdb (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""AntMaze: all three levels trained jointly from scratch, end to end from pixels (9 Dec 2026).

User decisions (9 Dec): level 1 = ResNet trained end to end (not frozen DINOv2); all levels trained together from the
start, as H-JEPA does (paper App. C.1: "trains all levels jointly from scratch in one end-to-end run, with upper-level
losses backpropagating through the encoders below"); two regularizer modes to compare:
  --mode slow_svreg   Slow SVReg at every level (content-geometry paper): SVReg floor + slowness on the last 1/8 +
                      gated residual predictor z_hat = z_t + c * f(z_<=t, a_<=t), c0 = 0.1
  --mode sigreg       H-JEPA: SIGReg (weight 0.09, 1024 directions, one test per timestep), plain predictor

Layout, as H-JEPA (config/train/base/ant.yaml, ant_hjepa_l3.yaml, models/jepa.py, models/hjepa.py):
  level 1  model step = 5 env steps; z1 = [proprio MLP(qpos[2:] + qvel = 27) | ResNet(pixels 64 px)]; action
           = the 5 x 8 = 40 env actions -> 10-d action embedding
  level 2  z2 = MLP(z1) on every 2nd level-1 state (stride 2, window 1); macro-action = small transformer over the
           2 level-1 ACTION EMBEDDINGS it spans -> 4 numbers + LayerNorm -> 10-d embedding. It never sees a latent,
           so it cannot carry the next state (the 8 Dec leak came from feeding it latent chunks).
  level 3  the same on level 2.
  One clip = 13 level-1 states (61 env steps) -> 7 level-2 -> 4 level-3. Each level trains on a random 4-state crop of
  its own stream: 3 history states, 3 teacher-forced one-step targets. No stop-gradient anywhere.

Encoder (content-geometry paper, Table 6, maze column): pre-activation ResNet, 5 stages, BatchNorm, flatten readout,
D = 128 (--encoder gn_gem for the Cube column: GroupNorm + GeM). Upper predictor depth 5, width 224 (H-JEPA ant).

Memory (user rules): lazy H5 reads, <= 2 loader workers, one GPU job, checkpoint every 15 min, resumable.

python experiments/antmaze/joint/train_ant_joint.py --mode slow_svreg --tag j_smoke --max-minutes 3 --eval-every 200
-> data/ant_joint/runs/<tag>/ckpt.pt (resumes), results/antmaze/joint/<tag>.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import h5py
import hdf5plugin  # noqa: F401  (H5 pixel compression filter)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ask.system2.safe_runtime import Checkpointer, StepMeter, apply_limits, loader_kwargs
from ask.worldmodel.slow_svreg import (Encoder, GatedResidualPredictor, cost_to_goal_rho, jaggedness, participation_ratio,
                                ridge_r2, sigreg, slowness, svreg)

DATA = ROOT / "data" / "datasets"
TRAIN_H5 = DATA / "visual_antmaze_medium_explore_stitch_train.h5"
VAL_H5 = DATA / "visual_antmaze_medium_stitch_val.h5"
OUT = ROOT / "data" / "ant_joint"
SKIP, STRIDE, LEVELS, CROP = 5, 2, 3, 4      # env steps per level-1 step; upper stride; levels; states per crop
N1 = (CROP - 1) * STRIDE ** (LEVELS - 1) + 1  # 13 level-1 states per clip
SPAN = (N1 - 1) * SKIP + 1                    # 61 frames (env steps) per clip
BLOCK = 120                                   # frames read per episode visit
ACT_EMB = 10


# ------------------------------------------------------------------------------------------------------------ data
def proprio27(qpos, qvel):
    return np.concatenate([qpos[:, 2:], qvel], 1)          # H-JEPA keys_to_merge: qpos from index 2 (no xy) + qvel


def stats(path=TRAIN_H5):
    f = OUT / "stats.npz"
    if f.exists():
        return dict(np.load(f))
    f.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "r") as h:
        off, ln = h["ep_offset"][:], h["ep_len"][:]
        P, A = [], []
        for e in np.sort(np.random.default_rng(0).choice(len(off), 300, replace=False)):
            o, L = int(off[e]), int(ln[e])
            P.append(proprio27(h["qpos"][o:o + L], h["qvel"][o:o + L])); A.append(h["action"][o:o + L])
    P, A = np.concatenate(P), np.concatenate(A)
    s = dict(pm=P.mean(0), ps=P.std(0) + 1e-6, am=np.nanmean(A, 0), as_=np.nanstd(A, 0) + 1e-6)   # last action is NaN
    np.savez(f, **s)
    return s


def norm_act(a, st):
    """(..., 8) raw env actions -> normalised, NaN (episode end) -> 0."""
    return np.nan_to_num((a - st["am"]) / st["as_"]).astype(np.float32)


def read_clips(h, off, ln, e, wins, rng, st):
    """`wins` clips from one block of episode e: pixels (W,13,64,64,3) uint8, proprio (W,13,27), action (W,12,40)."""
    L = int(min(BLOCK, ln[e]))
    s0 = int(off[e] + rng.integers(0, ln[e] - L + 1))
    px = h["pixels"][s0:s0 + L]
    pr = (proprio27(h["qpos"][s0:s0 + L], h["qvel"][s0:s0 + L]) - st["pm"]) / st["ps"]
    ac = norm_act(h["action"][s0:s0 + L], st)
    t = rng.integers(0, L - SPAN + 1, wins)
    fi = t[:, None] + SKIP * np.arange(N1)                                    # (W, 13)
    ai = fi[:, :-1, None] + np.arange(SKIP)                                   # (W, 12, 5)
    return px[fi], pr[fi].astype(np.float32), ac[ai].reshape(wins, N1 - 1, SKIP * 8)


class Clips(IterableDataset):
    def __init__(self, path, eps, wins, seed):
        self.path, self.eps, self.wins, self.seed, self.st = path, eps, wins, seed, stats()

    def __iter__(self):
        w = get_worker_info()
        rng = np.random.default_rng(self.seed + (w.id if w else 0) * 1000003 + int(time.time()))
        with h5py.File(self.path, "r", rdcc_nbytes=8 * 2**20) as h:
            off, ln = h["ep_offset"][:], h["ep_len"][:]
            while True:
                parts = [read_clips(h, off, ln, e, self.wins, rng, self.st) for e in rng.integers(0, len(off), self.eps)]
                yield tuple(torch.from_numpy(np.concatenate([p[i] for p in parts])) for i in range(3))


def eval_set():
    """Whole episodes every 5 env steps (80 level-1 states): 100 train episodes to fit readouts, 200 val to score.
    Same episodes as experiments/antmaze/l1/compare_l1.py (seeds 1 and 2)."""
    st = stats(); sets = {}
    for split, path, n, seed in (("fit", TRAIN_H5, 100, 1), ("test", VAL_H5, 200, 2)):
        eps = []
        with h5py.File(path, "r") as h:
            off, ln = h["ep_offset"][:], h["ep_len"][:]
            for e in np.sort(np.random.default_rng(seed).choice(len(off), n, replace=False)):
                o, L = int(off[e]), int(ln[e])
                T = L // SKIP; idx = np.arange(T) * SKIP
                pr = (proprio27(h["qpos"][o:o + L], h["qvel"][o:o + L]) - st["pm"]) / st["ps"]
                ac = norm_act(h["action"][o:o + T * SKIP], st).reshape(T, SKIP * 8)
                eps.append((h["pixels"][o:o + L][idx], pr[idx].astype(np.float32), ac[:-1], h["xy"][o:o + L][idx].astype(np.float64)))
        sets[split] = eps
    return sets


# ----------------------------------------------------------------------------------------------------------- model
class MacroAction(nn.Module):
    """H-JEPA's SequenceEncoder: a chunk of lower-level ACTION embeddings (B, T, L, A) -> (B, T, 4) + LayerNorm."""

    def __init__(self, inp=ACT_EMB, out=4, d_model=64, max_chunk=STRIDE):
        super().__init__()
        self.step = nn.Linear(inp, d_model)
        self.pos = nn.Parameter(torch.zeros(max_chunk + 1, d_model)); nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, 2, 2 * d_model, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 1)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model), nn.Linear(d_model, out))
        self.ln = nn.LayerNorm(out, eps=1e-6)

    def forward(self, x):
        B, T, L, A = x.shape
        h = self.step(x.reshape(B * T, L, A)) + self.pos[1:L + 1]
        h = torch.cat([self.pos[0].expand(B * T, 1, -1), h], 1)
        return self.ln(self.head(self.enc(h)[:, 0])).reshape(B, T, -1)


class Level1(nn.Module):
    def __init__(self, D, P, encoder, gated, img=64):
        super().__init__()
        if encoder == "bn_flatten":      # paper's maze column; 64 px -> stride-1 stem -> 2 x 2 x 256 before the readout
            self.pix = Encoder(D - P, norm="bn", readout="flatten", stem_stride=1, img=img)
        else:                            # paper's Cube column
            self.pix = Encoder(D - P, norm="gn", readout="gem", stem_stride=1)
        self.prop = nn.Sequential(nn.Linear(27, 256), nn.GELU(), nn.Linear(256, P))
        self.act = nn.Linear(SKIP * 8, ACT_EMB)
        self.pred = GatedResidualPredictor(D, ACT_EMB, depth=6, width=384, heads=6, hist=CROP - 1, gated=gated)

    def encode(self, px, pr):
        """px uint8 (B, T, 64, 64, 3) on GPU, pr (B, T, 27) -> (B, T, D). Proprio first, pixels last (the slow
        channels, the last 1/8, are then visual)."""
        B, T = px.shape[:2]
        x = px.reshape(B * T, *px.shape[2:]).permute(0, 3, 1, 2).float().div(255)
        return torch.cat([self.prop(pr), self.pix(x).reshape(B, T, -1)], -1)


class Upper(nn.Module):
    def __init__(self, D, gated):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(D, 384), nn.GELU(), nn.Linear(384, D))         # latent_mlp, no final LN
        self.macro = MacroAction()
        self.act = nn.Linear(4, ACT_EMB)
        self.pred = GatedResidualPredictor(D, ACT_EMB, depth=5, width=224, heads=8, hist=CROP - 1, gated=gated)

    def up(self, z_low, a_low):
        """z_low (B, n, D), a_low (B, n-1, ACT_EMB) -> z (B, m, D), a (B, m-1, ACT_EMB), m = (n-1)/2 + 1."""
        z = self.enc(z_low[:, ::STRIDE])
        m = z.shape[1]
        idx = torch.arange(m - 1, device=z.device)[:, None] * STRIDE + torch.arange(STRIDE, device=z.device)
        return z, self.act(self.macro(a_low[:, idx]))


class Joint(nn.Module):
    def __init__(self, mode, D=128, P=32, encoder="bn_flatten", lam=None, beta=None):
        super().__init__()
        self.mode = mode
        gated = mode == "slow_svreg"
        self.l1 = Level1(D, P, encoder, gated)
        self.ups = nn.ModuleList([Upper(D, gated) for _ in range(LEVELS - 1)])
        self.lam = lam if lam is not None else (10.0 if gated else 0.09)
        self.beta = (beta if beta is not None else 1 / self.lam) if gated else 0.0
        self.k = max(1, D // 8); self.D = D

    def levels(self, px, pr, ac):
        """All levels of whole sequences: lists of z (B, n_l, D) and a (B, n_l - 1, ACT_EMB)."""
        Z, A = [self.l1.encode(px, pr)], [self.l1.act(ac)]
        for u in self.ups:
            z, a = u.up(Z[-1], A[-1]); Z.append(z); A.append(a)
        return Z, A

    def reg(self, z):
        if self.mode == "sigreg":                                    # H-JEPA: one test per timestep, M = 1024
            return torch.stack([sigreg(z[:, t], 1024) for t in range(z.shape[1])]).mean()
        return svreg(z.reshape(-1, self.D))                          # paper: pooled over batch and time

    def loss(self, px, pr, ac):
        Z, A = self.levels(px, pr, ac)
        preds = [self.l1.pred] + [u.pred for u in self.ups]
        total, logs = 0.0, {}
        for lv, (z, a, P) in enumerate(zip(Z, A, preds), 1):
            s = int(torch.randint(0, z.shape[1] - CROP + 1, ()))       # one random 4-state crop per level (H-JEPA)
            zc, ac_ = z[:, s:s + CROP].float(), a[:, s:s + CROP - 1].float()
            zh = P(zc[:, :-1], ac_)
            pred = (zh - zc[:, 1:]).pow(2).sum(-1).mean()
            reg = self.reg(zc)
            slow = slowness(zc[..., -self.k:]) if self.beta > 0 else zc.new_zeros(())
            total = total + pred + self.lam * reg + self.beta * slow
            copy = (zc[:, :-1] - zc[:, 1:]).pow(2).sum(-1).mean().detach()
            logs.update({f"l{lv}_pred": pred.item(), f"l{lv}_reg": reg.item(), f"l{lv}_slow": slow.item(),
                         f"l{lv}_pvc": (pred / (copy + 1e-9)).item()})
        return total, logs


# -------------------------------------------------------------------------------------------------------- map checks
@torch.no_grad()
def map_checks(model, sets, dv):
    """Per level, whole episodes: xy ridge R2 and median error (fit on train episodes, scored on val), cost-to-goal
    rho, jaggedness J (1 = smooth), participation ratio PR, one-step prediction / "nothing changes" (pvc < 1 = the
    predictor beats copying)."""
    model.eval()
    enc = {}
    for k, eps in sets.items():
        out = []
        for px, pr, ac, xy in eps:
            Z, A = model.levels(torch.from_numpy(px)[None].to(dv), torch.from_numpy(pr)[None].to(dv), torch.from_numpy(ac)[None].to(dv))
            out.append(([z[0].float() for z in Z], [a[0].float() for a in A], xy))
        enc[k] = out
    preds = [model.l1.pred] + [u.pred for u in model.ups]
    res = {}
    for lv in range(LEVELS):
        s = STRIDE ** lv
        get = lambda k: [(Z[lv].cpu().numpy(), xy[::s][:len(Z[lv])]) for Z, _, xy in enc[k]]
        F_, T_ = get("fit"), get("test")
        zf, yf = np.concatenate([z for z, _ in F_]), np.concatenate([y for _, y in F_])
        zt, yt = np.concatenate([z for z, _ in T_]), np.concatenate([y for _, y in T_])
        r2 = ridge_r2(zf, yf, zt, yt)
        mu, sd = zf.mean(0), zf.std(0) + 1e-6
        W = np.linalg.solve(((zf - mu) / sd).T @ ((zf - mu) / sd) + np.eye(zf.shape[1]), ((zf - mu) / sd).T @ (yf - yf.mean(0)))
        err = np.linalg.norm(((zt - mu) / sd) @ W + yf.mean(0) - yt, axis=1)
        pe, ce = [], []
        for Z, A, _ in enc["test"]:
            z, a = Z[lv], A[lv]
            n = len(z) - CROP + 1
            if n < 1:
                continue
            idx = torch.arange(n, device=dv)[:, None] + torch.arange(CROP, device=dv)
            zz, aa = z[idx], a[idx[:, :-1]]
            zh = preds[lv](zz[:, :-1], aa)[:, -1]
            pe.append((zh - zz[:, -1]).pow(2).sum(-1)); ce.append((zz[:, -2] - zz[:, -1]).pow(2).sum(-1))
        res[f"z{lv + 1}"] = dict(xy_r2=round(float(r2.mean()), 3), xy_p50=round(float(np.median(err)), 3),
                                 rho=round(cost_to_goal_rho(zt, yt), 3),
                                 J=round(float(np.nanmean([jaggedness(z) for z, _ in T_])), 3),
                                 PR=round(participation_ratio(zt), 1),
                                 pvc=round((torch.cat(pe).mean() / torch.cat(ce).mean()).item(), 4))
    model.train()
    return res


# ------------------------------------------------------------------------------------------------------------ main
MODE_DEFAULTS = {
    # content-geometry paper Table 6, Medium-maze column: encoders Adam lr 1e-3, predictors AdamW lr 5e-4, lambda 10,
    # batch 32, no schedule. Upper levels follow the same split (their encoder + macro-action = "encoder").
    "slow_svreg": dict(lr1=1e-3, lr_pred=5e-4, lr_up=1e-3, wd=0.0, cosine=False, eps=16),
    # H-JEPA ant: AdamW wd 1e-3, lr 5e-5 level 1 / 1e-5 upper, 1 % warm-up + cosine, batch 128 clips
    "sigreg": dict(lr1=5e-5, lr_pred=5e-5, lr_up=1e-5, wd=1e-3, cosine=True, eps=64),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(MODE_DEFAULTS), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--encoder", choices=["bn_flatten", "gn_gem"], default="bn_flatten")
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--P", type=int, default=32, help="proprio part of the level-1 latent")
    ap.add_argument("--lam", type=float, default=None, help="default 10 (slow_svreg) / 0.09 (sigreg)")
    ap.add_argument("--beta", type=float, default=None, help="slow weight, default 1/lam (slow_svreg only)")
    ap.add_argument("--lr1", type=float); ap.add_argument("--lr-pred", type=float); ap.add_argument("--lr-up", type=float)
    ap.add_argument("--steps", type=int, default=100000, help="also the cosine length")
    ap.add_argument("--max-minutes", type=float, default=0, help="training minutes (evaluations not counted)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eps", type=int, default=None, help="episodes per batch (default: 16 = 32 clips, paper; sigreg 64)")
    ap.add_argument("--wins", type=int, default=2, help="clips per episode (batch = eps x wins clips)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--train-h5", default=str(TRAIN_H5), help="smoke tests: the val file")
    a = ap.parse_args()
    d = MODE_DEFAULTS[a.mode]
    a.lr1, a.lr_pred, a.lr_up = a.lr1 or d["lr1"], a.lr_pred or d["lr_pred"], a.lr_up or d["lr_up"]
    a.eps = a.eps or d["eps"]
    apply_limits(); torch.manual_seed(0)
    dv = torch.device("cuda")
    model = Joint(a.mode, a.D, a.P, a.encoder, a.lam, a.beta).to(dv)
    preds = [model.l1.pred] + [u.pred for u in model.ups]
    ids = {id(p) for m in preds for p in m.parameters()}
    enc1 = [p for p in model.l1.parameters() if id(p) not in ids]
    enc_up = [p for p in model.ups.parameters() if id(p) not in ids]
    pred_ps = [p for m in preds for p in m.parameters()]
    if a.mode == "slow_svreg":     # paper: Adam on the encoders, AdamW on the predictors
        opt = [torch.optim.Adam([dict(params=enc1, lr=a.lr1), dict(params=enc_up, lr=a.lr_up)]),
               torch.optim.AdamW(pred_ps, lr=a.lr_pred)]
    else:                          # H-JEPA: one AdamW, level 1 vs upper learning rates
        up_pred = [p for m in preds[1:] for p in m.parameters()]
        opt = [torch.optim.AdamW([dict(params=enc1 + list(preds[0].parameters()), lr=a.lr1),
                                  dict(params=enc_up + up_pred, lr=a.lr_up)], weight_decay=d["wd"])]
    base = [[g["lr"] for g in o.param_groups] for o in opt]
    ck = Checkpointer(OUT / "runs" / a.tag / "ckpt.pt", every_min=15)
    st = ck.load(); step, spent, hist = 0, 0.0, []
    if st:
        model.load_state_dict(st["model"])
        for o, s_ in zip(opt, st["opt"]):
            o.load_state_dict(s_)
        step, spent, hist = st["step"], st["spent"], st["hist"]; print(f"resumed at step {step}", flush=True)
    args = dict(vars(a), lam=model.lam, beta=model.beta, wd=d["wd"], cosine=d["cosine"])
    state = lambda: dict(model=model.state_dict(), opt=[o.state_dict() for o in opt], step=step, spent=spent, hist=hist, args=args)
    n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    print(f"[{a.tag}] {a.mode}: level 1 {n(model.l1):.1f} M, levels 2-3 {n(model.ups):.1f} M, lam {model.lam}, beta "
          f"{model.beta:.4f}, lr {a.lr1}/{a.lr_pred}/{a.lr_up}, clip {N1} level-1 states", flush=True)
    t = time.time(); sets = eval_set(); print(f"eval set loaded in {time.time() - t:.0f} s", flush=True)
    out = ROOT / "results" / "antmaze" / "joint" / f"{a.tag}.json"; out.parent.mkdir(parents=True, exist_ok=True)
    meter = StepMeter(ROOT / "logs" / "jobs" / f"train_ant_joint_{a.tag}.meter.json")

    def report(L=None):
        hist.append(dict(step=step, train_min=round(spent / 60, 2), **(L or {}), eval=map_checks(model, sets, dv)))
        out.write_text(json.dumps(dict(args=args, step_ms=round(1000 * spent / max(step, 1), 1), meter=meter.summary(),
                                       history=hist), indent=1))
        print(f"EVAL step {step} ({hist[-1]['train_min']} min) {json.dumps(hist[-1]['eval'])}", flush=True)

    if not hist:
        report()
    dl = DataLoader(Clips(a.train_h5, a.eps, a.wins, seed=step), batch_size=None, **loader_kwargs(a.workers))
    model.train(); t0 = time.time(); acc = {}
    for px, pr, ac in dl:
        if step >= a.steps or (a.max_minutes and spent > a.max_minutes * 60):
            break
        if d["cosine"]:                                  # H-JEPA: 1 % linear warm-up, then cosine (paper: no schedule)
            f = min(1.0, (step + 1) / max(1, a.steps // 100)) * 0.5 * (1 + math.cos(math.pi * min(step, a.steps) / a.steps))
            for o, bs in zip(opt, base):
                for g, b in zip(o.param_groups, bs):
                    g["lr"] = b * f
        with torch.autocast("cuda", torch.bfloat16):
            loss, logs = model.loss(px.to(dv, non_blocking=True), pr.to(dv, non_blocking=True), ac.to(dv, non_blocking=True))
        for o in opt:
            o.zero_grad(set_to_none=True)
        loss.backward()
        if d["cosine"]:                                  # H-JEPA clips at 1.0; the paper does not clip
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opt:
            o.step()
        step += 1; meter.step()
        for k, v in logs.items():
            acc.setdefault(k, []).append(v)
        if step % 100 == 0:
            torch.cuda.synchronize()
            now = time.time(); spent += now - t0; t0 = now
            L = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}; acc = {}
            if not all(np.isfinite(v) for v in L.values()):
                raise RuntimeError(f"loss is not finite at step {step}: {L}")
            print(f"  step {step} {L} {1000 * spent / step:.0f} ms/step {meter.summary()}", flush=True)
            ck.maybe_save(state)
            if step % a.eval_every == 0:
                report(L)
            t0 = time.time()
    if hist[-1]["step"] != step:
        report()
    ck.save(state())
    print("RESULT", json.dumps(meter.write()), flush=True)


if __name__ == "__main__":
    main()
