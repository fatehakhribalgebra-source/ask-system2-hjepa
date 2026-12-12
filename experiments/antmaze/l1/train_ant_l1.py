# Copied from experiments/antmaze/l1/train_ant_l1.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Level 1 for AntMaze: the ~40 M JEPA (long_f05 architecture) on ant frames, Slow SVReg (8 Dec 2026).

Plan: docs/notes/2026-12-08_queue_levels.md. Model = the lab's PointMaze world model (DINOv2 ViT-S/14 frozen, global
projector 1 x 384, ViT predictor depth 6, width 404 = 384 visual + 10 proprio + 10 action), warm-started from
checkpoints/ts_many/long_f05.pt (projector + predictor; shapes match). New for the ant:
  - action encoder: 5 env steps x 8 = 40 numbers per model step -> 10   (the ball: 5 x 2 = 10 -> 10)
  - proprio encoder: the H5 'proprio' (29 numbers) -> 10                 (the ball: x, y, vx, vy -> 10)
Frames: H5 pixels are 64 x 64; they are scaled to 224 on the GPU for DINOv2. Model step = 5 env steps (as H-JEPA's
level 1 and long_f05), windows of 4 frames (3 history + 1 target).

Loss (no stop-gradient by default; --sg puts it back = the lab's loss):
  pred   MSE of predicted next (visual + proprio) embedding vs the encoded one
  curv   0.1 x cosine curvature (the lab's straightening term, kept as in long_f05)
  reg    SVReg: sliced variance floor over the batch (--floor) AND around each episode's own mean (--floor-within)
  slow   --slow x slowness of the last 1/8 of the visual latent (Slow SVReg, paper eq. 2)

Memory (user, 8 Dec: the PC must not freeze): the 20.5 GB train H5 is never loaded; each DataLoader worker (<= 2) reads
one 100-frame block per episode and cuts windows from it, about 20 MB per batch. GPU capped by safe_runtime.

python experiments/antmaze/l1/train_ant_l1.py --tag smoke --max-minutes 3 --eval-every 400
-> data/ant_l1/runs/<tag>/ckpt.pt (resumes), results/antmaze/l1/<tag>.json, checkpoints/ant_l1/<tag>.pt when finished

Held-out eval (val split, episodes never trained on): xy ridge readout from the latent (fitted on train frames) median
error and R2; one-step prediction error in the latent (relative to the latent's variance) and in xy (readout of the
predicted latent vs the true next xy); latent spread (all / within episode); participation ratio.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import h5py
import hdf5plugin  # noqa: F401  (registers the H5 pixel compression filter)
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ask.system2.safe_runtime import Checkpointer, StepMeter, loader_kwargs

DATA = ROOT / "data" / "datasets"
TRAIN_H5 = DATA / "visual_antmaze_medium_explore_stitch_train.h5"
VAL_H5 = DATA / "visual_antmaze_medium_stitch_val.h5"
OUT = ROOT / "data" / "ant_l1"
SKIP, H, BLOCK = 5, 4, 100          # env steps per model step, frames per window, frames read per episode visit
SPAN = SKIP * H                     # env steps covered by one window (frames t, t+5, t+10, t+15; actions t .. t+19)


# ------------------------------------------------------------------------------------------------------------ data
def stats():
    """Mean / std of proprio (29) and action (8) from 300 random train episodes (cached)."""
    f = OUT / "stats.npz"
    if f.exists():
        return dict(np.load(f))
    f.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(TRAIN_H5, "r") as h:
        off, ln = h["ep_offset"][:], h["ep_len"][:]
        rng = np.random.default_rng(0)
        P, A = [], []
        for e in np.sort(rng.choice(len(off), 300, replace=False)):
            P.append(h["proprio"][off[e]:off[e] + ln[e]]); A.append(h["action"][off[e]:off[e] + ln[e]])
    P, A = np.concatenate(P), np.concatenate(A)
    # the last step of every episode (step 401 of 402) has a NaN action: no action follows the last frame
    s = dict(pm=P.mean(0), ps=P.std(0) + 1e-6, am=np.nanmean(A, 0), as_=np.nanstd(A, 0) + 1e-6)
    np.savez(f, **s)
    return s


def read_windows(h, off, ln, e, wins, rng, st):
    """One block of one episode -> `wins` windows. Returns uint8 frames (W,H,64,64,3), proprio (W,H,29),
    action (W,H,40), xy (W,H,2)."""
    L = int(min(BLOCK, ln[e]))
    s0 = int(off[e] + rng.integers(0, ln[e] - L + 1))
    px, pr, ac, xy = (h[k][s0:s0 + L] for k in ("pixels", "proprio", "action", "xy"))
    t = rng.integers(0, L - SPAN + 1, wins)
    fi = t[:, None] + SKIP * np.arange(H)                                    # (W, H) frame index in the block
    ai = fi[..., None] + np.arange(SKIP)                                     # (W, H, 5) env actions per model step
    a = np.nan_to_num((ac[ai] - st["am"]) / st["as_"]).reshape(wins, H, SKIP * 8)   # episode's last action is NaN -> mean
    return px[fi], ((pr[fi] - st["pm"]) / st["ps"]).astype(np.float32), a.astype(np.float32), xy[fi].astype(np.float32)


class AntStream(IterableDataset):
    """Endless batches of `eps` episodes x `wins` windows, read lazily (each worker opens its own H5 handle)."""

    def __init__(self, path, eps, wins, seed):
        self.path, self.eps, self.wins, self.seed, self.st = path, eps, wins, seed, stats()

    def __iter__(self):
        w = get_worker_info()
        rng = np.random.default_rng(self.seed + (w.id if w else 0) * 1000003 + int(time.time()))
        with h5py.File(self.path, "r", rdcc_nbytes=8 * 2**20) as h:
            off, ln = h["ep_offset"][:], h["ep_len"][:]
            while True:
                parts = [read_windows(h, off, ln, e, self.wins, rng, self.st) for e in rng.integers(0, len(off), self.eps)]
                yield tuple(torch.from_numpy(np.stack([p[i] for p in parts])) for i in range(4))   # (E, W, H, ...)


def fixed_set(path, n_eps, wins, seed):
    """A fixed, small evaluation set (same every call): (E, W, H, ...) tensors."""
    st = stats(); rng = np.random.default_rng(seed)
    with h5py.File(path, "r") as h:
        off, ln = h["ep_offset"][:], h["ep_len"][:]
        parts = [read_windows(h, off, ln, e, wins, rng, st) for e in np.sort(rng.choice(len(off), n_eps, replace=False))]
    return tuple(torch.from_numpy(np.stack([p[i] for p in parts])) for i in range(4))


def top_std(x, m, centred=False):
    """Std along the m largest eigen-directions of the covariance of x (N, D). Unlike random slices, one inflated
    direction cannot lift all of them over the floor (Kitchen lesson, system2/slow_svreg.spectral_floor)."""
    x = x.float()
    xc = x if centred else x - x.mean(0)
    ev = torch.linalg.eigvalsh(xc.T @ xc / (len(x) - 1) + 1e-6 * torch.eye(x.shape[1], device=x.device))
    return ev[-m:].clamp(min=0).add(1e-8).sqrt()


# ----------------------------------------------------------------------------------------------------------- model
def build_model(init):
    from experiments.pointmaze_ts.ts_world import World
    from models.proprio import ProprioceptiveEmbedding
    W = World()
    wm, dv = W.wm, W.device
    wm.decoder, wm.train_decoder = None, False
    wm.straighten, wm.straighten_scale, wm.curvature_mode = True, 0.1, "cos"
    wm.action_encoder = ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=SKIP * 8, emb_dim=10).to(dv)
    wm.proprio_encoder = ProprioceptiveEmbedding(num_frames=1, tubelet_size=1, in_chans=29, emb_dim=10).to(dv)
    if init:
        sd = torch.load(ROOT / init, map_location="cpu", weights_only=False)["model"]
        for k, m in (("projector", wm.encoder.projector), ("predictor", wm.predictor)):
            m.load_state_dict({n: x.float() for n, x in sd[k].items()})
        print(f"warm start: projector + predictor from {init}", flush=True)
    for p in wm.encoder.base_model.parameters():
        p.requires_grad_(False)
    parts = dict(projector=wm.encoder.projector, predictor=wm.predictor, action=wm.action_encoder, proprio=wm.proprio_encoder)
    for m in parts.values():
        m.requires_grad_(True)
    return wm, parts, dv


IMG = 224          # DINOv2 input size (multiple of 14); set from --img-size. 70 = 5 x 5 patches, near the native 64 px


def to_visual(px, dv, size=None):
    """uint8 (..., 64, 64, 3) on CPU -> normalised (..., 3, S, S) on GPU (the lab's default_transform), S = IMG."""
    S = size or IMG
    lead = px.shape[:-3]
    x = px.to(dv, non_blocking=True).reshape(-1, *px.shape[-3:]).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=S, mode="bilinear", align_corners=False)
    return ((x - 0.5) / 0.5).reshape(*lead, 3, S, S)


def forward(wm, batch, dv):
    """batch (E, W, H, ...) -> z (E*W, H, 1, 404) all frames encoded."""
    px, pr, ac, _ = batch
    E, Wn = px.shape[:2]
    vis = to_visual(px.flatten(0, 1), dv)
    with torch.autocast("cuda", torch.bfloat16):
        z = wm.encode(dict(visual=vis, proprio=pr.flatten(0, 1).to(dv)), ac.flatten(0, 1).to(dv))
    return z, E, Wn


@torch.no_grad()
def encode_visual(wm, batch, dv, chunk=64):
    px, pr, ac, xy = batch
    out = []
    pxf, prf, acf = px.flatten(0, 1), pr.flatten(0, 1), ac.flatten(0, 1)
    for i in range(0, len(pxf), chunk):
        with torch.autocast("cuda", torch.bfloat16):
            z = wm.encode(dict(visual=to_visual(pxf[i:i + chunk], dv), proprio=prf[i:i + chunk].to(dv)), acf[i:i + chunk].to(dv))
            zh = wm.predict(z[:, :wm.num_hist])
        out.append((z.float(), zh.float()))
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


@torch.no_grad()
def evaluate(wm, fit, val, dv):
    wm.eval()
    zf, _ = encode_visual(wm, fit, dv)
    zv, zh = encode_visual(wm, val, dv)
    vis = lambda z: wm.visual_only(z).flatten(2)                            # (N, H, 384)
    Xf, Yf = vis(zf).flatten(0, 1).double(), fit[3].flatten(0, 2).to(dv).double()
    mu = Xf.mean(0); A = torch.cat([Xf - mu, torch.ones(len(Xf), 1, device=dv, dtype=Xf.dtype)], 1)
    w = torch.linalg.solve(A.T @ A + 1.0 * torch.eye(A.shape[1], device=dv, dtype=A.dtype), A.T @ Yf)
    read = lambda q: torch.cat([q.double() - mu, torch.ones(len(q), 1, device=dv, dtype=torch.float64)], 1) @ w
    Xv, Yv = vis(zv), val[3].flatten(0, 1).to(dv).double()                 # (N, H, 384), (N, H, 2)
    p = read(Xv.flatten(0, 1)); y = Yv.flatten(0, 1)
    err = (p - y).norm(dim=1)
    r2 = 1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    # one-step prediction: predicted frame num_hist vs encoded frame num_hist
    nh = wm.num_hist
    zp = vis(zh)[:, -1]; zt = Xv[:, nh]
    lat_rel = ((zp - zt) ** 2).sum(-1).mean() / Xv.flatten(0, 1).var(0).sum()
    perr = (read(zp) - Yv[:, nh]).norm(dim=1)
    stay = (Yv[:, nh] - Yv[:, nh - 1]).norm(dim=1)                          # baseline: "the ant does not move"
    u = F.normalize(torch.randn(384, 256, device=dv, generator=torch.Generator(device=dv).manual_seed(0)), dim=0)
    E = val[0].shape[0]
    ze = Xv.reshape(E, -1, 384)
    x = Xv.flatten(0, 1).double(); x = x - x.mean(0)
    ev = torch.linalg.eigvalsh(x.T @ x / len(x))
    wm.train()
    return dict(xy_p50=round(err.median().item(), 3), xy_r2=round(r2.mean().item(), 3),
                pred_lat_rel=round(lat_rel.item(), 4), pred_xy_p50=round(perr.median().item(), 3),
                still_xy_p50=round(stay.median().item(), 3),
                std_all=round((Xv.flatten(0, 1) @ u).std(0).mean().item(), 3),
                std_within_ep=round(((ze - ze.mean(1, True)).flatten(0, 1) @ u).std(0).mean().item(), 3),
                PR=round((ev.sum() ** 2 / (ev ** 2).sum()).item(), 1))


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--init", default="checkpoints/ts_many/long_f05.pt", help="'' = from the lab's released weights")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--max-minutes", type=float, default=0, help="training minutes (evaluations not counted)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eps", type=int, default=16, help="episodes per batch")
    ap.add_argument("--wins", type=int, default=4, help="windows per episode")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--enc-lr", type=float, default=1e-4, help="projector")
    ap.add_argument("--new-lr", type=float, default=1e-3, help="the new action and proprio encoders")
    ap.add_argument("--reg", type=float, default=1.0)
    ap.add_argument("--floor", type=float, default=0.5)
    ap.add_argument("--floor-within", type=float, default=0.25)
    ap.add_argument("--img-size", type=int, default=224, help="DINOv2 input size, a multiple of 14 (70: 5 x 5 patches)")
    ap.add_argument("--top", type=int, default=0, help="m > 0: floor the m largest eigen-directions instead of random slices")
    ap.add_argument("--slow", type=float, default=0.1, help="Slow SVReg weight on the last 1/8 of the visual latent")
    ap.add_argument("--sg", action="store_true", help="stop-gradient on the target (the lab's loss)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cosine", action="store_true")
    a = ap.parse_args()
    global IMG
    assert a.img_size % 14 == 0, "--img-size must be a multiple of 14 (DINOv2 patches)"
    IMG = a.img_size
    torch.manual_seed(0)
    wm, parts, dv = build_model(a.init)
    opt = torch.optim.AdamW([dict(params=parts["projector"].parameters(), lr=a.enc_lr),
                             dict(params=parts["predictor"].parameters(), lr=a.lr),
                             dict(params=[p for k in ("action", "proprio") for p in parts[k].parameters()], lr=a.new_lr)])
    base_lr = [g["lr"] for g in opt.param_groups]
    ck = Checkpointer(OUT / "runs" / a.tag / "ckpt.pt", every_min=15)
    st = ck.load(); step, spent, hist = 0, 0.0, []
    if st:
        for k, m in parts.items():
            m.load_state_dict(st["model"][k])
        opt.load_state_dict(st["opt"]); step, spent, hist = st["step"], st["spent"], st["hist"]
        print(f"resumed at step {step}", flush=True)
    state = lambda: dict(model={k: m.state_dict() for k, m in parts.items()}, opt=opt.state_dict(), step=step, spent=spent, hist=hist, args=vars(a))
    fit = fixed_set(TRAIN_H5, 200, 4, 1)          # readout fit: 200 train episodes x 4 windows x 4 frames
    val = fixed_set(VAL_H5, 200, 4, 2)            # held out: 200 val episodes
    n_tr = sum(p.numel() for g in opt.param_groups for p in g["params"])
    print(f"[{a.tag}] trainable {n_tr / 1e6:.2f} M, total {sum(p.numel() for p in wm.parameters()) / 1e6:.1f} M", flush=True)
    out = ROOT / "results" / "antmaze" / "l1" / f"{a.tag}.json"; out.parent.mkdir(parents=True, exist_ok=True)
    meter = StepMeter(ROOT / "logs" / "jobs" / f"train_ant_l1_{a.tag}.meter.json")

    def report(loss=None):
        hist.append(dict(step=step, train_min=round(spent / 60, 2), **(loss or {}), eval=evaluate(wm, fit, val, dv)))
        out.write_text(json.dumps(dict(args=vars(a), step_ms=round(1000 * spent / max(step, 1), 1), meter=meter.summary(), history=hist), indent=1))
        print(f"EVAL step {step} ({hist[-1]['train_min']} min) {hist[-1]['eval']}", flush=True)

    if not hist:
        report()
    dl = DataLoader(AntStream(TRAIN_H5, a.eps, a.wins, seed=step), batch_size=None, **loader_kwargs(a.workers))
    k_slow = 384 // 8
    wm.train(); t0 = time.time(); acc = {}
    for batch in dl:
        if step >= a.steps or (a.max_minutes and spent > a.max_minutes * 60):
            break
        for g, b in zip(opt.param_groups, base_lr):
            g["lr"] = b * min(1.0, (step + 1) / 500) * ((0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / a.steps))) if a.cosine else 1.0)
        z, E, Wn = forward(wm, batch, dv)
        with torch.autocast("cuda", torch.bfloat16):
            zh = wm.predict(z[:, :wm.num_hist])
        z, zh = z.float(), zh.float(); cut = -wm.action_dim
        tgt = z[:, wm.num_pred:, :, :cut]
        pred = F.mse_loss(zh[..., :cut], tgt.detach() if a.sg else tgt)
        v = wm.visual_only(z)                                               # (E*W, H, 1, 384)
        curv = wm.total_curvature(v, mode="cos")
        f = v.reshape(E, -1, v.shape[-1])
        if a.top:                       # spectral floor on the top-m eigen-directions (system2/slow_svreg.spectral_floor)
            s_all, s_in = top_std(f.flatten(0, 1), a.top), top_std((f - f.mean(1, True)).flatten(0, 1), a.top, centred=True)
        else:                           # sliced floor: std along 256 random directions
            u = F.normalize(torch.randn(v.shape[-1], 256, device=dv), dim=0)
            s_all = (f.flatten(0, 1) @ u).std(0)
            s_in = ((f - f.mean(1, True)) @ u).pow(2).mean((0, 1)).add(1e-6).sqrt()
        reg = F.relu(a.floor - s_all).pow(2).mean() / a.floor ** 2 + F.relu(a.floor_within - s_in).pow(2).mean() / a.floor_within ** 2
        b = v.flatten(2)[..., -k_slow:]                                     # (E*W, H, 48)
        slow = (b[:, 1:] - b[:, :-1]).pow(2).sum(-1).mean() / (2 * b.reshape(-1, k_slow).var(0).sum() + 1e-6)
        loss = pred + 0.1 * curv + a.reg * reg + a.slow * slow
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step(); step += 1; meter.step()
        for k, x in dict(pred=pred, curv=curv, reg=reg, slow=slow, std_all=s_all.mean(), std_in=s_in.mean()).items():
            acc.setdefault(k, []).append(x.detach())
        if step % 100 == 0:
            torch.cuda.synchronize()
            now = time.time(); spent += now - t0; t0 = now
            L = {k: round(torch.stack(x).mean().item(), 4) for k, x in acc.items()}; acc = {}
            if not np.isfinite(L["pred"]):
                raise RuntimeError(f"loss is not finite at step {step}")
            print(f"  step {step} {L} {1000 * spent / step:.0f} ms/step {meter.summary()}", flush=True)
            ck.maybe_save(state)
            if step % a.eval_every == 0:
                report(L)
            t0 = time.time()
    if hist[-1]["step"] != step:
        report()
    ck.save(state())
    if step >= a.steps:
        f = ROOT / "checkpoints" / "ant_l1" / f"{a.tag}.pt"; f.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model={k: {n: (x.half().cpu() if x.is_floating_point() else x.cpu()) for n, x in m.state_dict().items()} for k, m in parts.items()},
                        step=step, args=vars(a)), f)
        (OUT / "runs" / a.tag / "done.txt").write_text(str(step))
    print("RESULT", json.dumps(meter.write()), flush=True)


if __name__ == "__main__":
    main()
