# Copied from experiments/pointmaze_ts/train_many.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Train the lab's PointMaze world model on many mazes, so it has to read the walls from the image (3 Dec 2026).

Same network and same loss as the lab's (MSE on the next visual + proprio embedding with stop-gradient, 0.1 x cosine
curvature; DINOv2 frozen, no decoder), started from the released weights. Two changes:
  - data: many_mazes.py (frames are put together on the GPU, DINOv2 runs live);
  - the projector learns at --enc-lr (the lab: 1e-6, so it hardly moves), and SVReg keeps the latent from collapsing:
    a variance floor over the batch AND over the frames of one maze. With the first only, the latent could keep the maze
    (trivially predictable) and drop the ball.

python experiments/pointmaze_ts/train_many.py --tag short --max-minutes 10        # timing run
-> data/many_mazes/runs/<tag>/ckpt.pt (resumes), results/pointmaze_ts/many_mazes/<tag>.json

Evaluation, on mazes never trained on (many_mazes/test.npz), before training (= the released model) and during it:
  where    xy read from the latent by a ridge readout fitted on 400 TRAINING mazes: median error, share wrong by > 0.75
  predict  5 model steps from one frame: error of the end point; where the walls matter (the same actions without inner
           walls end > 0.5 away): share of predictions nearer the true end than the no-walls end; and where the maze
           differs from the original (> 0.5): share nearer the truth than the original maze's outcome
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import torch.nn.functional as F

from experiments.pointmaze_ts.ts_world import ROOT, World
from ask.system2.safe_runtime import Checkpointer, StepMeter

DATA = ROOT / "data" / "many_mazes"
CROP = 40


class Frames:
    """One split on the GPU: backgrounds + ball patches -> normalised frames."""

    def __init__(self, split, W):
        D = np.load(DATA / f"{split}.npz")
        dv = W.device
        self.names = D["names"]
        self.bg, self.crop = (torch.as_tensor(D[k], device=dv) for k in ("bg", "crop"))
        self.corner, self.maze = (torch.as_tensor(D[k].astype(np.int64), device=dv) for k in ("corner", "maze"))
        self.S = D["states"]
        self.cf = {k[3:]: D[k] for k in D.files if k.startswith("cf_")}
        pm, ps, am, as_ = (np.asarray(x, np.float32) for x in (W.pre.proprio_mean, W.pre.proprio_std, W.pre.action_mean, W.pre.action_std))
        self.prop = torch.as_tensor((self.S - pm) / ps, device=dv).float()
        self.act = torch.as_tensor((D["actions"].reshape(*D["actions"].shape[:2], 5, 2) - am) / as_, device=dv).float().flatten(2)
        self.eps = int((D["maze"] == 0).sum())
        self.r = torch.arange(CROP, device=dv)

    def images(self, e, t):
        """e, t: (N,) -> (N, 3, 224, 224) normalised as the lab's default_transform."""
        x = self.bg[self.maze[e]]
        n = torch.arange(len(e), device=x.device)[:, None, None]
        c = self.corner[e, t]
        x[n, c[:, 0, None, None] + self.r[None, :, None], c[:, 1, None, None] + self.r[None, None]] = self.crop[e, t]
        return (x.permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5


@torch.no_grad()
def encode(wm, fr, e, t, batch=256):
    out = []
    for i in range(0, len(e), batch):
        with torch.autocast("cuda", torch.bfloat16):
            z = wm.encode_obs(dict(visual=fr.images(e[i:i + batch], t[i:i + batch])[:, None], proprio=fr.prop[e[i:i + batch], t[i:i + batch]][:, None]))["visual"]
        out.append(z.flatten(1).float())
    return torch.cat(out)


@torch.no_grad()
def evaluate(wm, tr, te):
    wm.eval()
    dv = te.prop.device
    rng = torch.Generator(device=dv).manual_seed(0)
    # readout fitted on 400 training mazes x 20 frames
    e = torch.arange(0, len(tr.S), max(1, len(tr.S) // 400), device=dv)[:400].repeat_interleave(20)
    t = torch.arange(20, device=dv).repeat(len(e) // 20)
    z = encode(wm, tr, e, t).double(); y = torch.as_tensor(tr.S, device=dv)[e, t, :2].double()
    mu = z.mean(0); X = torch.cat([z - mu, torch.ones(len(z), 1, device=dv)], 1)
    w = torch.linalg.solve(X.T @ X + 1.0 * torch.eye(X.shape[1], device=dv), X.T @ y)
    read = lambda q: (torch.cat([q.double() - mu, torch.ones(len(q), 1, device=dv)], 1) @ w).cpu().numpy()
    E, T = te.S.shape[:2]
    e = torch.arange(E, device=dv).repeat_interleave(T); t = torch.arange(T, device=dv).repeat(E)
    zt = encode(wm, te, e, t)
    werr = np.linalg.norm(read(zt) - te.S.reshape(-1, 4)[:, :2], axis=1).reshape(E, T)
    pred = []
    for i in range(0, E, 128):
        b = torch.arange(i, min(E, i + 128), device=dv); t0 = torch.zeros_like(b)
        with torch.autocast("cuda", torch.bfloat16):
            o, _ = wm.rollout(dict(visual=te.images(b, t0)[:, None], proprio=te.prop[b, :1]), te.act[b, :5])
        pred.append(o["visual"][:, -1].flatten(1).float())
    p = read(torch.cat(pred)); end = te.S[:, 5, :2]
    d = lambda a, b: np.linalg.norm(a - b, axis=1)
    perr, op, og = d(p, end), te.cf["open"][:, 5], te.cf["original"][:, 5]
    walls, changed = d(op, end) > 0.5, d(og, end) > 0.5                 # nan (start inside an old wall) -> False
    group = np.array([n if n in ("original", "closed", "shortcut", "new") else "random" for n in te.names])[te.maze.cpu().numpy()]
    res = {}
    for g in ("random", "original", "closed", "shortcut", "new"):
        m = group == g; mw, mc = m & walls, m & changed
        res[g] = dict(where_p50=round(float(np.median(werr[m])), 3), where_wrong=round(float((werr[m] > 0.75).mean()), 3),
                      pred_p50=round(float(np.median(perr[m])), 3), n_walls=int(mw.sum()),
                      pred_p50_walls=round(float(np.median(perr[mw])), 3), nearer_truth_than_no_walls=round(float((perr < d(p, op))[mw].mean()), 3))
        if mc.sum() and g != "original":
            res[g] |= dict(n_changed=int(mc.sum()), nearer_truth_than_original=round(float((perr < d(p, og))[mc].mean()), 3))
    # spread of the latent: whole set, and around each maze's own mean
    u = F.normalize(torch.randn(zt.shape[1], 256, device=dv, generator=rng), dim=0)
    zm = zt.reshape(len(te.names), -1, zt.shape[1])
    res["latent"] = dict(std_all=round((zt @ u).std(0).mean().item(), 3), std_within_maze=round(((zm - zm.mean(1, True)).flatten(0, 1) @ u).std(0).mean().item(), 3))
    wm.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--max-minutes", type=float, default=0, help="training minutes (evaluations not counted)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--mazes", type=int, default=16, help="mazes per batch")
    ap.add_argument("--wins", type=int, default=4, help="windows per maze")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--enc-lr", type=float, default=1e-4)
    ap.add_argument("--reg", type=float, default=1.0, help="weight of the two variance floors (0 = the lab's loss)")
    ap.add_argument("--floor", type=float, default=0.5)
    ap.add_argument("--floor-within", type=float, default=0.25)
    ap.add_argument("--cosine", action="store_true", help="learning rate falls to 5 %% over --steps")
    a = ap.parse_args()
    torch.manual_seed(0)
    W = World(); wm = W.wm; dv = W.device
    wm.decoder, wm.train_decoder = None, False
    wm.straighten, wm.straighten_scale, wm.curvature_mode = True, 0.1, "cos"
    for p in wm.encoder.base_model.parameters():
        p.requires_grad_(False)
    parts = dict(projector=wm.encoder.projector, predictor=wm.predictor, action=wm.action_encoder, proprio=wm.proprio_encoder)
    for m in parts.values():
        m.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=parts["projector"].parameters(), lr=a.enc_lr), dict(params=[p for k in ("predictor", "action", "proprio") for p in parts[k].parameters()], lr=a.lr)])
    base_lr = [g["lr"] for g in opt.param_groups]
    ck = Checkpointer(DATA / "runs" / a.tag / "ckpt.pt", every_min=15)
    st = ck.load(); step, spent, hist = 0, 0.0, []
    if st:
        for k, m in parts.items():
            m.load_state_dict(st["model"][k])
        opt.load_state_dict(st["opt"]); step, spent, hist = st["step"], st["spent"], st["hist"]
    state = lambda: dict(model={k: m.state_dict() for k, m in parts.items()}, opt=opt.state_dict(), step=step, spent=spent, hist=hist, args=vars(a))
    tr, te = Frames("train", W), Frames("test", W)
    print(f"[{a.tag}] {len(tr.names)} training mazes, {tr.S.shape[0] * tr.S.shape[1]} frames; {len(te.names)} test mazes; "
          f"trainable {sum(p.numel() for g in opt.param_groups for p in g['params']) / 1e6:.1f} M", flush=True)
    out = ROOT / "results" / "pointmaze_ts" / "many_mazes" / f"{a.tag}.json"; out.parent.mkdir(parents=True, exist_ok=True)

    def report(loss=None):
        hist.append(dict(step=step, train_min=round(spent / 60, 2), **(loss or {}), eval=evaluate(wm, tr, te)))
        out.write_text(json.dumps(dict(args=vars(a), step_ms=round(1000 * spent / max(step, 1), 1), history=hist), indent=1))
        h = hist[-1]; print(f"EVAL step {step} ({h['train_min']} min) {loss or ''}", flush=True)
        for k, v in h["eval"].items():
            print(f"   {k:9s} {v}", flush=True)

    if not hist:
        report()
    meter = StepMeter(ROOT / "logs" / "jobs" / f"train_many_{a.tag}.meter.json")
    nM, T, H = len(tr.names), tr.S.shape[1], wm.num_hist + wm.num_pred
    wm.train()
    t0 = time.time(); acc = {}
    while step < a.steps and not (a.max_minutes and spent > a.max_minutes * 60):
        for g, b in zip(opt.param_groups, base_lr):
            g["lr"] = b * min(1.0, (step + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / a.steps)) if a.cosine else 1.0)
        mz = torch.randint(0, nM, (a.mazes,), device=dv).repeat_interleave(a.wins)
        e = mz * tr.eps + torch.randint(0, tr.eps, mz.shape, device=dv)
        t = torch.randint(0, T - H + 1, mz.shape, device=dv)
        ee, tt = e[:, None].expand(-1, H), t[:, None] + torch.arange(H, device=dv)
        vis = tr.images(ee.flatten(), tt.flatten()).unflatten(0, (len(e), H))
        with torch.autocast("cuda", torch.bfloat16):
            z = wm.encode(dict(visual=vis, proprio=tr.prop[ee, tt]), tr.act[ee, tt])
            zh = wm.predict(z[:, :wm.num_hist])
        z, zh = z.float(), zh.float(); cut = -wm.action_dim
        pred = F.mse_loss(zh[..., :cut], z[:, wm.num_pred:, :, :cut].detach())
        v = wm.visual_only(z)
        curv = wm.total_curvature(v, mode="cos")
        f = v.reshape(a.mazes, -1, v.shape[-1])
        u = F.normalize(torch.randn(v.shape[-1], 256, device=dv), dim=0)
        s_all = (f.flatten(0, 1) @ u).std(0)
        s_in = ((f - f.mean(1, True)) @ u).pow(2).mean((0, 1)).add(1e-6).sqrt()
        reg = F.relu(a.floor - s_all).pow(2).mean() / a.floor ** 2 + F.relu(a.floor_within - s_in).pow(2).mean() / a.floor_within ** 2
        loss = pred + 0.1 * curv + a.reg * reg
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step(); step += 1; meter.step()
        for k, x in dict(pred=pred, curv=curv, reg=reg, std_all=s_all.mean(), std_in=s_in.mean()).items():
            acc.setdefault(k, []).append(x.detach())
        if step % 200 == 0:
            torch.cuda.synchronize()
            now = time.time(); spent += now - t0; t0 = now
            L = {k: round(torch.stack(x).mean().item(), 4) for k, x in acc.items()}; acc = {}
            if not np.isfinite(L["pred"]):
                raise RuntimeError(f"loss is not finite at step {step}")
            print(f"  step {step} {L} {1000 * spent / step:.0f} ms/step", flush=True)
            ck.maybe_save(state)
            if step % a.eval_every == 0:
                report(L)
            t0 = time.time()
    if hist[-1]["step"] != step:
        report()
    ck.save(state())
    if step >= a.steps:                                             # small copy for the repository, then the 'finished' mark
        f = ROOT / "checkpoints" / "ts_many" / f"{a.tag}.pt"; f.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model={k: {n: (x.half().cpu() if x.is_floating_point() else x.cpu()) for n, x in m.state_dict().items()} for k, m in parts.items()},
                        step=step, args=vars(a)), f)
        (DATA / "runs" / a.tag / "done.txt").write_text(str(step))
    print("RESULT", json.dumps(meter.write()), flush=True)


if __name__ == "__main__":
    main()
