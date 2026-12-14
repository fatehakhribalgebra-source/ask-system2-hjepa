"""The SV / SIG split with the LAB'S head (temporal-straightening GlobalProjector), first-person PointMaze Large. 14 Dec 2026.

Same loss, predictor, gate and restarts as train_split.py. What changes is the head and what it reads:
  train_split.py : DINOv2 CLS + 2x2 grid + proprio (1926) -> LayerNorm, MLP 2048 -> 384
  here           : DINOv2 14x14 patch tokens (196 px, encode_patches.py) -> the lab's GlobalProjector: 1x1 conv, GroupNorm,
                   3 strided 3x3 convs (GroupNorm, GELU), average pool, 1x1 conv, LayerNorm -> 384
The class is the lab's own code, with its dino_global.yaml settings; weights start RANDOM (not the lab's). Image only: no
proprio goes into the head or the predictor, so neither heading nor the eating flag is given to the model.
  z = [ z_sv 192 | z_sig 192 ],   L = pred + lam_sv * SVReg_sliced(z_sv) + 0.1 * R_slow(last 4 of z_sv) + 0.09 * SIGReg(z_sig)
No stop-gradient, no top-k floor. Optional split term (--lam-kl, off by default):
  + lam_kl * KL( p(z_sv, z_sig) || p(z_sv) p(z_sig) ), Gaussian, = 1/2 (logdet C_sv + logdet C_sig - logdet C)
measured on one batch of --kl-states independent states (one per window + extra random states; neighbours in time would
fake dependence), correlation matrix + 1e-5 I, no running average. kl_floor = the same batch with z_sig shuffled.

The tokens (30 GB) stay on disk. A pool of --pool episodes sits on the GPU and one episode is replaced every --swap steps,
so every training episode is used and RAM stays small.

python experiments/pointmaze_ego/train_split_lab.py --tag lab
-> checkpoints/pointmaze_split/<tag>_sv<lam>.pt, results/pointmaze_ego/split/<tag>_sv<lam>.json
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np
import torch
import torch.nn as nn

from experiments.pointmaze_ego.train_split import D, D_SV, H, SKIP, Maze, loss_fn, path_rho, spearman
from system2.slow_svreg import GatedResidualPredictor, participation_ratio, ridge_r2

T, TOK = 80, (196, 384)
EP_BYTES = T * TOK[0] * TOK[1] * 2
POOL_DTYPE, SUFFIX = torch.float16, "sv"


class Opts:
    """several optimisers stepped together."""

    def __init__(self, opts):
        self.opts = opts

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()

    def state_dict(self):
        return [o.state_dict() for o in self.opts]


def batch_kl(z, ridge=1e-5):
    z = z.double()
    z = (z - z.mean(0)) / z.std(0).clamp(min=1e-9)
    C = z.T @ z / (len(z) - 1) + ridge * torch.eye(z.shape[1], device=z.device, dtype=z.dtype)
    ld = lambda M: 2 * torch.linalg.cholesky(M).diagonal().log().sum()
    return (0.5 * (ld(C[:D_SV, :D_SV]) + ld(C[D_SV:, D_SV:]) - ld(C))).float()


def make(a):
    model = LabSplit(c0=a.c0).cuda()
    return model, torch.optim.AdamW(model.parameters(), lr=a.lr)


def lab_projector():
    spec = importlib.util.spec_from_file_location("lab_dino", ROOT / "third_party/temporal-straightening/models/dino.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    conv = [SimpleNamespace(kernel_size=3, stride=2, padding=1, in_dim=384, out_dim=384) for _ in range(3)]
    return m.GlobalProjector(in_dim=384, out_dim=D, hidden=384, conv_layers=conv, pool_hw=1)


class LabSplit(nn.Module):
    def __init__(self, c0=0.1):
        super().__init__()
        self.head = lab_projector()
        self.pred = GatedResidualPredictor(D, SKIP * 2, act_emb=10, depth=6, width=384, heads=6, hist=H - 1, c0=c0)

    def encode(self, tok, _=None):
        """tok: (..., 196, 384) patch tokens -> (..., 384)"""
        lead = tok.shape[:-2]
        x = tok.reshape(-1, *TOK).transpose(1, 2).reshape(-1, 384, 14, 14)
        return self.head(x).reshape(*lead, D)


class Split:
    """one dataset: patch tokens read per episode from disk, and the small per-state arrays in memory."""

    def __init__(self, d, tokens=True):
        d = ROOT / d
        shards = sorted(d.glob("w*.h5"))
        self.file = d / "patch14_s5.bin"
        arrs = {k: [] for k in ("action", "proprio", "xy", "eating")}
        for s in shards:
            with h5py.File(s, "r") as h:
                self.maze = json.loads(h.attrs["config"])["maze"]
                for k in arrs:
                    v = h[k][:int(h.attrs["n_frames"]) // (T * SKIP) * T * SKIP]
                    arrs[k].append(v.reshape(-1, T * SKIP, *v.shape[1:]))
        a = {k: np.concatenate(v) for k, v in arrs.items()}
        self.n = len(a["xy"])
        assert not tokens or self.file.stat().st_size == self.n * EP_BYTES
        self.act = np.nan_to_num(a["action"]).reshape(self.n, T, -1).astype(np.float32)       # the 5 actions after state t
        self.xy, self.eating = a["xy"][:, ::SKIP], a["eating"][:, ::SKIP]
        self.yaw = np.arctan2(a["proprio"][:, ::SKIP, 1], a["proprio"][:, ::SKIP, 0])         # for checks only

    def tokens(self, e):
        x = np.fromfile(self.file, np.float16, EP_BYTES // 2, offset=int(e) * EP_BYTES)
        return torch.from_numpy(x.reshape(T, *TOK))


@torch.no_grad()
def encode_eps(model, split, eps):
    model.eval()
    out = []
    for e in eps:
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model.encode(split.tokens(e).cuda().float()).float())
    model.train()
    return torch.stack(out)                                      # (E, T, D) on the GPU


@torch.no_grad()
def evaluate(model, tr, va, maze, fit_eps):
    ztr, zv = encode_eps(model, tr, fit_eps), encode_eps(model, va, range(va.n))
    model.eval()
    a = torch.from_numpy(va.act).cuda()
    w = torch.arange(T - H + 1)[:, None] + torch.arange(H)       # all windows of each val episode
    z, act = zv[:, w].flatten(0, 1), a[:, w[:, :-1]].flatten(0, 1)
    with torch.autocast("cuda", torch.bfloat16):
        zh = torch.cat([model.pred(z[i:i + 2048, :-1], act[i:i + 2048]) for i in range(0, len(z), 2048)]).float()
    model.train()
    f, v = ztr.flatten(0, 1).cpu().numpy(), zv.flatten(0, 1).cpu().numpy()
    p = np.random.default_rng(0).permutation(len(f))             # ridge_r2 picks alpha on the last 20 % of the rows
    f, xf, xv, yaw = f[p], tr.xy[fit_eps].reshape(-1, 2)[p], va.xy.reshape(-1, 2), va.yaw.reshape(-1)
    hf, hv = tr.yaw[fit_eps].reshape(-1)[p], np.c_[np.cos(yaw), np.sin(yaw)]
    cells = maze.cells(xv)
    rng = np.random.default_rng(1)
    i, j = rng.integers(0, len(v), 400000), rng.integers(0, len(v), 400000)
    same = np.abs((yaw[i] - yaw[j] + np.pi) % (2 * np.pi) - np.pi) < np.radians(20)
    i, j = i[same], j[same]
    from experiments.pointmaze_ego.eval_split import gauss_mi
    out = dict(mi_val=gauss_mi(v[:, :D_SV], v[:, D_SV:]), mi_val_floor=gauss_mi(v[:, :D_SV], v[rng.permutation(len(v))][:, D_SV:]))
    for nm, s in (("sv", slice(0, D_SV)), ("sig", slice(D_SV, D))):
        out[f"xy_r2_{nm}"] = float(np.mean(ridge_r2(f[:, s], xf, v[:, s], xv)))
        out[f"path_rho_{nm}"] = path_rho(v[:, s], cells, maze)
        out[f"path_rho_same_heading_{nm}"] = spearman(np.linalg.norm(v[i][:, s] - v[j][:, s], axis=1), maze.path(cells[i], cells[j]))
        out[f"heading_r2_{nm}"] = float(np.mean(ridge_r2(f[:, s], np.c_[np.cos(hf), np.sin(hf)], v[:, s], hv)))
        out[f"PR_{nm}"] = participation_ratio(v[:, s])
        var = z[..., s].reshape(-1, D_SV).var(0)
        out[f"pred_rel_{nm}"] = ((zh - z[:, 1:])[..., s].pow(2).sum(-1).mean() / var.sum()).item()
        out[f"copy_rel_{nm}"] = ((z[:, :-1] - z[:, 1:])[..., s].pow(2).sum(-1).mean() / var.sum()).item()
        out[f"std_{nm}"] = var.sqrt().mean().item()
    return out


def run(a, lam_sv, tr, va, maze, pool):
    tag = f"{a.tag}_{SUFFIX}{lam_sv:g}"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model, opt = make(a)
    ck, rs = ROOT / "checkpoints/pointmaze_split", ROOT / "results/pointmaze_ego/split"
    fit_eps = np.sort(np.random.default_rng(123).choice(tr.n, min(250, tr.n), replace=False))
    log = dict(args=vars(a), lam_sv=lam_sv, train_episodes=tr.n, states=tr.n * T, train_log=[], evals=[], gate=None, status="running")
    queue = []

    def save(step):
        tmp = ck / f"{tag}.tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), args=vars(a), lam_sv=lam_sv, step=step), tmp)
        tmp.replace(ck / f"{tag}.pt")

    print(f"RUN {tag}: lam_sv {lam_sv:g}", flush=True)
    t0 = t_ck = time.time()
    status, off = "done", torch.arange(H, device="cuda")
    for step in range(1, a.steps + 1):
        if len(pool["eps"]) < tr.n and step % a.swap == 0:       # replace the oldest episode of the pool
            if not queue:
                queue = rng.permutation(tr.n).tolist()
            e = queue.pop()
            if e not in pool["set"]:
                k = pool["next"]
                pool["set"].discard(int(pool["eps"][k]))
                pool["set"].add(e)
                pool["eps"][k], pool["next"] = e, (k + 1) % len(pool["eps"])
                pool["tok"][k].copy_(tr.tokens(e))
                pool["act"][k].copy_(torch.from_numpy(tr.act[e]))
        k = torch.randint(len(pool["eps"]), (a.batch, 1), device="cuda")
        t = torch.randint(T - H + 1, (a.batch, 1), device="cuda") + off
        total, parts = loss_fn(model, pool["tok"][k, t].float(), None, pool["act"][k, t[:, :-1]], lam_sv, a.beta, a.lam_sig)
        w_kl = a.lam_kl * min(1.0, max(0.0, (step - a.kl_from) / (a.kl_full - a.kl_from)))     # the map forms first
        if w_kl > 0:
            m = a.kl_states - a.batch
            k2, t2 = torch.randint(len(pool["eps"]), (m,), device="cuda"), torch.randint(T, (m,), device="cuda")
            with torch.autocast("cuda", torch.bfloat16):
                zk = model.encode(torch.cat([pool["tok"][k[:, 0], t[:, 0]], pool["tok"][k2, t2]]).float())
            kl = batch_kl(zk.float())
            total = total + w_kl * kl
            parts["kl"] = kl
            if step % 200 == 0:
                with torch.no_grad():
                    parts["kl_floor"] = batch_kl(torch.cat([zk[:, :D_SV], zk[torch.randperm(len(zk), device="cuda"), D_SV:]], 1).float())
        opt.zero_grad(set_to_none=True)
        total.backward()
        if w_kl > 0:
            parts["grad"] = nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        if step % 200 == 0 or step == 1:
            rec = dict(step=step, total=total.item(), **{q: v.item() for q, v in parts.items()})
            log["train_log"].append(rec)
            print("  ".join(f"{q} {v:.4f}" if isinstance(v, float) else f"{q} {v}" for q, v in rec.items())
                  + f"  {step / (time.time() - t0):.1f} it/s", flush=True)
            if not np.isfinite(rec["total"]):
                status = "nan"
                break
        at_gate = a.gate_step and step == a.gate_step
        if step % a.eval_every == 0 or step == a.steps or at_gate:
            ev = dict(step=step, minutes=(time.time() - t0) / 60, **evaluate(model, tr, va, maze, fit_eps))
            log["evals"].append(ev)
            print("EVAL " + "  ".join(f"{q} {v:.3f}" if isinstance(v, float) else f"{q} {v}" for q, v in ev.items()), flush=True)
            if at_gate:
                ok = ev["xy_r2_sv"] >= 0.85 and ev["path_rho_sv"] >= 0.5
                log["gate"] = dict(step=step, xy_r2_sv=ev["xy_r2_sv"], path_rho_sv=ev["path_rho_sv"], need_r2=0.85, need_rho=0.5, passed=bool(ok))
                print(f"GATE {'PASS' if ok else 'FAIL'} {log['gate']}", flush=True)
                save(step)
                if not ok:
                    status = "gate_failed"
                    break
            (rs / f"{tag}.json").write_text(json.dumps(log, indent=1))
        if time.time() - t_ck > a.ckpt_minutes * 60:
            save(step)
            t_ck = time.time()
            print(f"checkpoint at step {step}", flush=True)
    log["status"], log["minutes"] = status, (time.time() - t0) / 60
    save(step)
    (rs / f"{tag}.json").write_text(json.dumps(log, indent=1))
    print(f"END {tag}: {status} at step {step}, {log['minutes']:.1f} min, peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
    return status


def main(more_args=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="lab")
    ap.add_argument("--train", default="data/pointmaze_ego/large_obj_train")
    ap.add_argument("--val", default="data/pointmaze_ego/large_obj_val")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lams", default="10,30,100")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lam-sig", type=float, default=0.09)
    ap.add_argument("--c0", type=float, default=0.1)
    ap.add_argument("--pool", type=int, default=600, help="episodes on the GPU (12 MB each)")
    ap.add_argument("--swap", type=int, default=2, help="replace one pool episode every this many steps")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--gate-step", type=int, default=10000)
    ap.add_argument("--ckpt-minutes", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam-kl", type=float, default=0.0)
    ap.add_argument("--kl-from", type=int, default=2000, help="the KL weight rises from 0 here")
    ap.add_argument("--kl-full", type=int, default=6000, help="to its full value here")
    ap.add_argument("--kl-states", type=int, default=1536)
    ap.add_argument("--clip", type=float, default=10.0, help="gradient norm limit, only with the KL")
    if more_args:
        more_args(ap)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    tr, va, maze, t0 = Split(a.train), Split(a.val), Maze(), time.time()
    n = min(a.pool, tr.n)
    eps = np.random.default_rng(a.seed).permutation(tr.n)[:n]
    tok = torch.empty((n, T, *TOK), dtype=POOL_DTYPE, device="cuda")
    for k, e in enumerate(eps):
        tok[k].copy_(tr.tokens(e))
    pool = dict(eps=eps, set=set(eps.tolist()), next=0, tok=tok, act=torch.from_numpy(tr.act[eps]).cuda())
    print(f"{tr.n} train episodes = {tr.n * T} states, pool {n} episodes ({tok.nbytes / 2 ** 30:.1f} GB) loaded in {time.time() - t0:.0f} s", flush=True)
    for lam in [float(x) for x in a.lams.split(",")]:
        status = run(a, lam, tr, va, maze, pool)
        if status != "gate_failed":
            sys.exit(0 if status == "done" else 4)
    print("ALL SVReg WEIGHTS FAILED THE GATE", flush=True)
    sys.exit(3)


if __name__ == "__main__":
    main()
