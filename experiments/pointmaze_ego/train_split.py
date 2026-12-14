"""Split world model in first-person PointMaze Large: half the latent for the map (SV), half for events (SIG). 14 Dec 2026.

Frozen DINOv2 ViT-S/14 features (encode_dino.py: CLS + 2x2 grid, 1920) and
the proprio (6) go through one trained head (LayerNorm, 1926 -> 2048 -> 384) to
  z = [ z_sv (192) | z_sig (192) ]
and a gated residual predictor, z_hat_{t+1} = z_t + c * f(z_<=t, a_t), c0 = 0.1, depth 6, 3-state history, sees both.

Loss, NO stop-gradient, NO KL term, NO top-k floor:
  L = sum || z_hat_{t+1} - z_{t+1} ||^2                       (sum over dims, mean over batch and time)
    + lam_sv  * SVReg_sliced(z_sv, 256 random directions)     (std >= 1 floor, content-geometry paper eq. 1; 10)
    + beta    * R_slow(last 4 dims of z_sv)                   (0.1)
    + lam_sig * SIGReg(z_sig)                                 (0.09; repo sigreg, one test per timestep, 1024 directions)
AdamW 5e-4, batch 256, 50k steps. Model step = 5 env steps. The features sit on the GPU, so there is no DataLoader, no
worker process and no pinned memory.

Gate at --gate-step (10k), from z_sv on val: ridge xy R^2 >= 0.85 and Spearman(latent distance, maze BFS path distance)
>= 0.5. On failure training restarts from scratch with the next weight of --lams (10, 30, 100). If the last one fails
the script stops and says so (exit code 3).

The head and the predictor start from random weights; only DINOv2 is pretrained, and it stays frozen.
proprio[5] is the simulator's eating flag. It is set to 0 in load_split (14 Dec), so the model must SEE eating in the image;
the input keeps its size (1926) with one dead number.

python experiments/pointmaze_ego/train_split.py --tag smoke --steps 300 --eval-every 300 --gate-step 0
python experiments/pointmaze_ego/train_split.py --tag split
-> checkpoints/pointmaze_split/<tag>_sv<lam>.pt, results/pointmaze_ego/split/<tag>_sv<lam>.json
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
from scipy.stats import rankdata

from system2.slow_svreg import GatedResidualPredictor, participation_ratio, ridge_r2, sigreg, slowness, svreg

D, D_SV, K_SLOW = 384, 192, 4
SKIP, H = 5, 4                      # env steps per model step; states per window (3 history + 1 target)
SPAN = SKIP * (H - 1)               # env steps from the first to the last state of a window


def load_split(d, dv):
    """Features (on the GPU, fp16) + small per-frame arrays + valid window starts of one split."""
    d = ROOT / d
    meta = json.load(open(d / "dino_s14_g2.json"))
    feats = torch.from_numpy(np.load(d / "dino_s14_g2.npy", mmap_mode="c")).to(dv)
    arrs = {k: [] for k in ("action", "proprio", "xy", "eating")}
    starts, eps = [], []
    for s, off, n in zip(meta["shards"], meta["offsets"], meta["sizes"]):
        with h5py.File(d / s, "r") as h:
            for k in arrs:
                arrs[k].append(h[k][:n])
            for o, ln in zip(h["ep_offset"][:], h["ep_len"][:]):
                eps.append((off + o, ln))
                starts.append(off + o + np.arange(ln - SPAN))      # last state of a window stays inside the episode
    arrs = {k: np.concatenate(v) for k, v in arrs.items()}
    arrs["action"] = np.nan_to_num(arrs["action"])                 # NaN only at an episode's last frame, never used
    arrs["proprio"][:, 5] = 0                                      # hide the eating flag from the model
    sm = {k: torch.from_numpy(v.astype(np.float32)).to(dv) for k, v in arrs.items()}
    return dict(feats=feats, sm=sm, np=arrs, starts=torch.from_numpy(np.concatenate(starts)).to(dv), eps=eps)


def windows(split, idx):
    """idx: (B,) start frames -> feats (B, H, F), proprio (B, H, 6), actions (B, H-1, SKIP*2)."""
    fi = idx[:, None] + SKIP * torch.arange(H, device=idx.device)
    ai = fi[:, :-1, None] + torch.arange(SKIP, device=idx.device)
    return split["feats"][fi].float(), split["sm"]["proprio"][fi], split["sm"]["action"][ai].flatten(2)


class SplitL1(nn.Module):
    def __init__(self, F_in=1920, P=6, hidden=2048, c0=0.1):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(F_in + P), nn.Linear(F_in + P, hidden), nn.GELU(), nn.Linear(hidden, D))
        self.pred = GatedResidualPredictor(D, SKIP * 2, act_emb=10, depth=6, width=384, heads=6, hist=H - 1, c0=c0)

    def encode(self, feats, proprio):
        return self.head(torch.cat([feats, proprio], -1))


def loss_fn(model, f, p, a, lam_sv, beta, lam_sig):
    with torch.autocast("cuda", torch.bfloat16):
        z = model.encode(f, p)                                   # (B, H, D), no stop-gradient anywhere
        zh = model.pred(z[:, :-1], a)
    z, zh = z.float(), zh.float()                                # the statistics below need full precision
    pred = (zh - z[:, 1:]).pow(2).sum(-1).mean()
    sv = svreg(z[..., :D_SV].reshape(-1, D_SV), 256)
    slow = slowness(z[..., D_SV - K_SLOW:D_SV])
    sig = torch.stack([sigreg(z[:, t, D_SV:], 1024) for t in range(z.shape[1])]).mean()
    total = pred + lam_sv * sv + beta * slow + lam_sig * sig
    return total, dict(pred=pred, svreg=sv, slow=slow, sigreg=sig, gate_c=model.pred.c.abs().mean())


@torch.no_grad()
def encode_all(model, split, idx):
    return torch.cat([model.encode(split["feats"][j].float(), split["sm"]["proprio"][j]) for j in idx.split(8192)])


class Maze:
    """cells and all-pairs BFS path distance of the Large maze, without opening a renderer."""

    def __init__(self):
        from envs.pointmaze_ego.world import LARGE_MAZE, EgoMaze, parse
        env = EgoMaze.__new__(EgoMaze)
        env.wall = parse(LARGE_MAZE)
        env.free = [tuple(c) for c in np.argwhere(~env.wall)]
        env._dist = env._all_pairs()
        self.env = env

    def cells(self, xy):
        return np.array([self.env._idx[self.env.cell_of(p)] for p in xy])

    def path(self, ci, cj):
        return self.env._dist[ci, cj]


def spearman(a, b):
    """with average ranks: BFS distances are whole numbers, so ties are common."""
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def path_rho(z, cells, maze, n_pairs=20000, seed=0):
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(z), n_pairs), rng.integers(0, len(z), n_pairs)
    return spearman(np.linalg.norm(z[i] - z[j], axis=1), maze.path(cells[i], cells[j]))


@torch.no_grad()
def evaluate(model, tr, va, maze, dv, n=20000, seed=0):
    model.eval()
    rng = np.random.default_rng(seed)
    itr = np.sort(rng.choice(len(tr["feats"]), min(n, len(tr["feats"])), replace=False))
    iva = np.sort(rng.choice(len(va["feats"]), min(n, len(va["feats"])), replace=False))
    itr = rng.permutation(itr)                                   # ridge_r2 picks alpha on the last 20 % of the rows
    ztr = encode_all(model, tr, torch.from_numpy(itr).to(dv)).cpu().numpy()
    zva = encode_all(model, va, torch.from_numpy(iva).to(dv)).cpu().numpy()
    xy_tr, xy_va = tr["np"]["xy"][itr], va["np"]["xy"][iva]
    cells = maze.cells(xy_va)
    r2 = ridge_r2(ztr[:, :D_SV], xy_tr, zva[:, :D_SV], xy_va)
    r2_sig = ridge_r2(ztr[:, D_SV:], xy_tr, zva[:, D_SV:], xy_va)
    g = torch.Generator(device=dv).manual_seed(seed)
    st = va["starts"][torch.randperm(len(va["starts"]), device=dv, generator=g)[:4096]]
    f, p, a = windows(va, st)
    z = model.encode(f, p)
    zh = model.pred(z[:, :-1], a)
    out = dict(xy_r2_sv=float(np.mean(r2)), path_rho_sv=path_rho(zva[:, :D_SV], cells, maze),
               PR_sv=participation_ratio(zva[:, :D_SV]), PR_sig=participation_ratio(zva[:, D_SV:]),
               xy_r2_sig=float(np.mean(r2_sig)), path_rho_sig=path_rho(zva[:, D_SV:], cells, maze))
    for nm, s in (("sv", slice(0, D_SV)), ("sig", slice(D_SV, D))):
        var = z[..., s].reshape(-1, D_SV).var(0)
        out[f"pred_rel_{nm}"] = ((zh - z[:, 1:])[..., s].pow(2).sum(-1).mean() / var.sum()).item()
        out[f"copy_rel_{nm}"] = ((z[:, :-1] - z[:, 1:])[..., s].pow(2).sum(-1).mean() / var.sum()).item()
        out[f"std_{nm}_mean"], out[f"std_{nm}_min"] = var.sqrt().mean().item(), var.sqrt().min().item()
    model.train()
    return out


def run(a, lam_sv, tr, va, maze, dv):
    """one training run from scratch; returns 'done', 'gate_failed' or 'time'."""
    tag = f"{a.tag}_sv{lam_sv:g}"
    torch.manual_seed(a.seed)
    model = SplitL1(c0=a.c0).to(dv)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    ck = ROOT / "checkpoints" / "pointmaze_split"
    rs = ROOT / "results" / "pointmaze_ego" / "split"
    ck.mkdir(parents=True, exist_ok=True)
    rs.mkdir(parents=True, exist_ok=True)
    log = dict(args=vars(a), lam_sv=lam_sv, n_train=len(tr["feats"]), n_val=len(va["feats"]), train_log=[], evals=[],
               gate=None, status="running")

    def save(step):
        tmp = ck / f"{tag}.tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), args=vars(a), lam_sv=lam_sv, step=step), tmp)
        tmp.replace(ck / f"{tag}.pt")

    def write():
        (rs / f"{tag}.json").write_text(json.dumps(log, indent=1))

    print(f"RUN {tag}: lam_sv {lam_sv:g}", flush=True)
    t0 = t_ck = time.time()
    status = "done"
    for step in range(1, a.steps + 1):
        idx = tr["starts"][torch.randint(len(tr["starts"]), (a.batch,), device=dv)]
        f, p, act = windows(tr, idx)
        total, parts = loss_fn(model, f, p, act, lam_sv, a.beta, a.lam_sig)
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        if step % 200 == 0 or step == 1:
            rec = dict(step=step, total=total.item(), **{k: v.item() for k, v in parts.items()})
            log["train_log"].append(rec)
            print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items())
                  + f"  {step / (time.time() - t0):.1f} it/s", flush=True)
            if not np.isfinite(rec["total"]):
                status = "nan"
                break
        late = a.max_minutes and (time.time() - t0) / 60 > a.max_minutes
        at_gate = a.gate_step and step == a.gate_step
        if step % a.eval_every == 0 or step == a.steps or at_gate or late:
            ev = dict(step=step, minutes=(time.time() - t0) / 60, **evaluate(model, tr, va, maze, dv))
            log["evals"].append(ev)
            print("EVAL " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in ev.items()), flush=True)
            if at_gate:
                ok = ev["xy_r2_sv"] >= a.gate_r2 and ev["path_rho_sv"] >= a.gate_rho
                log["gate"] = dict(step=step, xy_r2_sv=ev["xy_r2_sv"], path_rho_sv=ev["path_rho_sv"], need_r2=a.gate_r2,
                                   need_rho=a.gate_rho, passed=bool(ok))
                print(f"GATE {'PASS' if ok else 'FAIL'} {log['gate']}", flush=True)
                save(step)
                if not ok and not a.gate_report_only:
                    status = "gate_failed"
                    break
            write()
        if time.time() - t_ck > a.ckpt_minutes * 60:
            save(step)
            t_ck = time.time()
            print(f"checkpoint at step {step}", flush=True)
        if late:
            status = "time"
            break
    log["status"], log["minutes"] = status, (time.time() - t0) / 60
    save(step)
    write()
    print(f"END {tag}: {status} at step {step}, {log['minutes']:.1f} min, "
          f"peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="split")
    ap.add_argument("--train", default="data/pointmaze_ego/large_obj_train")
    ap.add_argument("--val", default="data/pointmaze_ego/large_obj_val")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lams", default="10,30,100", help="SVReg weights: the first run, then the restarts after a failed gate")
    ap.add_argument("--beta", type=float, default=0.1, help="slowness weight")
    ap.add_argument("--lam-sig", type=float, default=0.09)
    ap.add_argument("--c0", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--gate-step", type=int, default=10000, help="0 = no gate")
    ap.add_argument("--gate-r2", type=float, default=0.85)
    ap.add_argument("--gate-rho", type=float, default=0.5)
    ap.add_argument("--gate-report-only", action="store_true", help="print the gate but train on after a failure")
    ap.add_argument("--ckpt-minutes", type=float, default=30)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop one run after this long (0 = no limit)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dv = "cuda"
    t0 = time.time()
    tr, va = load_split(a.train, dv), load_split(a.val, dv)
    maze = Maze()
    print(f"train {len(tr['feats'])} frames / {len(tr['starts'])} windows, val {len(va['feats'])} "
          f"(loaded in {time.time() - t0:.0f} s)", flush=True)
    for lam in [float(x) for x in a.lams.split(",")]:
        status = run(a, lam, tr, va, maze, dv)
        if status != "gate_failed":
            break
        print(f"gate failed with SVReg weight {lam:g}", flush=True)
    else:
        print("ALL SVReg WEIGHTS FAILED THE GATE", flush=True)
        sys.exit(3)
    sys.exit(0 if status in ("done", "time") else 4)


if __name__ == "__main__":
    main()
