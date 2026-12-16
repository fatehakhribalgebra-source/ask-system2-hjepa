"""The geometry ("where") head on Push-T: the repo's ResNet recipe (Slow SVReg) with the paper's PushT column. 16 Dec 2026.

Recipe of experiments/pointmaze_ego/train_paper_alone.py --method slow --impl lab (the ResNet head kept on 15 Dec), with the
PushT settings of arXiv 2611.35007 (Table 6, App. C.2) in place of the maze ones:
  encoder    --enc lab: the lab's own PushT ResNet (SmallResNetGeM: 5 blocks, GroupNorm, GeM with p = 1 at the start, LayerNorm on the
             output), as --impl lab on PointMaze. --enc repo: system2/slow_svreg.Encoder, no LayerNorm on the output; the first
             run (geo_resnet128): latent std 2.7, so SVReg was idle, and the head alone planned at 37 % (the paper: 87 %)
  predictor  the lab's block-causal ViT, depth 6, 3-frame history, 10-d action embedding, gated residual with c0 = 0.1
  loss       pred (mean over D) + lam * SVReg + (1 / lam) * slowness of the last 1/8 of z; no stop-gradient
  training   lam 100, Adam 1e-4 (encoder), AdamW 5e-4 (predictor), 50k steps x batch 32, 470k frames
Images only: no proprio, no state. States are used for the checks below, never for training.

Checks on the 21 held-out episodes (ridge fitted on training frames): agent, block xy, block angle R2; cost-to-goal rho (latent
distance against the paper's true state distance); one-step prediction error against "nothing changes"; participation ratio.

python experiments/pusht/train_geometry.py --tag geo_resnet128
-> checkpoints/pusht/<tag>.pt (full), <tag>_fp16.pt (to push), results/pusht/geometry/<tag>.json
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

from experiments.pusht.data import SKIP, Split, Windows
from system2.slow_svreg import Encoder, participation_ratio, ridge_r2, slowness, spearman, svreg

H = 4                                                           # 3 history states + the target
HIST_HEAD = H - 1


def lab_code(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "third_party/temporal-straightening/models" / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class GeometryPredictor(nn.Module):
    """train_paper_alone.LabPredictor with the latent size as an argument (the actions are normalised in data.py)."""

    def __init__(self, d, c0=0.1):
        super().__init__()
        self.d = d
        self.act = lab_code("proprio.py", "lab_proprio").ProprioceptiveEmbedding(in_chans=SKIP * 2, emb_dim=10)
        self.vit = lab_code("vit.py", "lab_vit").ViTPredictor(num_patches=1, num_frames=H - 1, dim=d + 10, depth=6, heads=16,
                                                            mlp_dim=2048, pool="mean", dropout=0.1, emb_dropout=0)
        self.c = nn.Parameter(torch.full((d,), c0))

    def forward(self, z, a):
        return z + self.c * self.vit(torch.cat([z, self.act(a)], -1))[..., :self.d]


class Geometry(nn.Module):
    def __init__(self, d=128, enc="lab"):
        super().__init__()
        self.d, self.lab, self.pred = d, enc == "lab", GeometryPredictor(d)
        self.enc = lab_code("encoder/resnet.py", "lab_resnet").SmallResNetGeM(dim=d, gem_p=1.0) if self.lab else Encoder(d)

    def encode(self, px):
        """uint8 (..., 224, 224, 3) -> (..., D)"""
        x = px.reshape(-1, *px.shape[-3:]).permute(0, 3, 1, 2).float() / 255
        return self.enc(x * 2 - 1 if self.lab else x).reshape(*px.shape[:-3], self.d)


def load_geometry(path):
    st = torch.load(path, map_location="cuda", weights_only=True)
    m = Geometry(st["d"], st.get("enc", "repo")).cuda()
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["model"].items()})
    return m.eval().requires_grad_(False)


def loss_fn(m, px, act, lam, total=False):
    with torch.autocast("cuda", torch.bfloat16):
        z = m.encode(px)
        zh = m.pred(z[:, :-1], act)
    z, zh = z.float(), zh.float()
    pred = (zh - z[:, 1:]).pow(2).mean() * (m.d if total else 1)     # mean over D = the lab's nn.MSELoss; total = the paper's norm
    reg, slow = svreg(z.reshape(-1, m.d), 256), slowness(z[..., -(m.d // 8):])
    return pred + lam * reg + slow / lam, dict(pred=pred, svreg=reg, slow=slow, gate=m.pred.c.abs().mean())


@torch.no_grad()
def encode_idx(encode, split, idx, batch=256):
    out = []
    for i in range(0, len(idx), batch):
        with torch.autocast("cuda", torch.bfloat16):
            out.append(encode(torch.from_numpy(split.pick(idx[i:i + batch])).cuda()).float())
    return torch.cat(out)


def targets(s):
    return np.c_[s[:, :4], np.cos(s[:, 4]), np.sin(s[:, 4])]


def state_distance(a, b):
    """the paper's: agent and block pixels, and the angle difference at 20 px per pi / 9."""
    ang = (a[:, 4] - b[:, 4] + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt(((a[:, :4] - b[:, :4]) ** 2).sum(1) + (ang * 20 / (np.pi / 9)) ** 2)


def map_checks(ztr, str_, zv, sv):
    """ridge readouts and distances of any latent (geometry or content)."""
    r2 = ridge_r2(ztr, targets(str_), zv, targets(sv))
    rng = np.random.default_rng(1)
    i, j = rng.integers(0, len(zv), 20000), rng.integers(0, len(zv), 20000)
    d = np.linalg.norm(zv[i] - zv[j], axis=1)
    return dict(agent_r2=float(r2[:2].mean()), block_xy_r2=float(r2[2:4].mean()), block_angle_r2=float(r2[4:].mean()),
                goal_rho=spearman(d, state_distance(sv[i], sv[j])),
                agent_rho=spearman(d, np.linalg.norm(sv[i, :2] - sv[j, :2], axis=1)),
                block_rho=spearman(d, np.linalg.norm(sv[i, 2:4] - sv[j, 2:4], axis=1)), PR=participation_ratio(zv))


@torch.no_grad()
def evaluate(m, tr, va, fit):
    m.eval()
    ztr, zv = encode_idx(m.encode, tr, fit), encode_idx(m.encode, va, np.arange(va.n))
    w = torch.from_numpy(va.starts(H)[:, None] + np.arange(H)).cuda()
    z, act = zv[w], torch.from_numpy(va.action).cuda()[w[:, :-1]]
    with torch.autocast("cuda", torch.bfloat16):
        zh = m.pred(z[:, :-1], act)
    m.train()
    var = zv.var(0).sum()
    return dict(map_checks(ztr.cpu().numpy(), tr.state[fit], zv.cpu().numpy(), va.state),
                pred_rel=((zh.float() - z[:, 1:]).pow(2).sum(-1).mean() / var).item(),
                copy_rel=((z[:, :-1] - z[:, 1:]).pow(2).sum(-1).mean() / var).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="geo_resnet128")
    ap.add_argument("--enc", default="lab", choices=("lab", "repo"))
    ap.add_argument("--sum-loss", action="store_true", help="prediction loss summed over the latent, not averaged")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lam", type=float, default=100.0)
    ap.add_argument("--enc-lr", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    tr, va = Split("train"), Split("val")
    data = Windows(tr, H, a.batch, a.seed)
    fit = np.sort(np.random.default_rng(123).choice(tr.n, min(6000, tr.n), replace=False))
    torch.cuda.set_per_process_memory_fraction(0.75)            # 12 of 16 GB: stop with an error, never crowd the PC
    m = Geometry(a.dim, a.enc).cuda()
    opts = [torch.optim.Adam(m.enc.parameters(), lr=a.enc_lr), torch.optim.AdamW(m.pred.parameters(), lr=a.lr)]
    ck, rs = ROOT / "checkpoints/pusht", ROOT / "results/pusht/geometry"
    ck.mkdir(parents=True, exist_ok=True)
    rs.mkdir(parents=True, exist_ok=True)
    log = dict(args=vars(a), train_states=int(tr.n), windows=len(data.starts), val_states=int(va.n), train_log=[], evals=[], status="running")
    start, full = 0, ck / f"{a.tag}.pt"
    if full.exists():                                           # continue after a crash
        st = torch.load(full, map_location="cuda", weights_only=True)
        m.load_state_dict(st["model"])
        for o, s in zip(opts, st["opts"]):
            o.load_state_dict(s)
        start, log = st["step"], json.loads((rs / f"{a.tag}.json").read_text())
        log["train_log"] = [r for r in log["train_log"] if r["step"] <= start]
        print(f"resumed at step {start}", flush=True)
    print(f"{tr.n} train states, {len(data.starts)} windows, {va.n} val states; encoder "
          f"{sum(p.numel() for p in m.enc.parameters()) / 1e6:.1f} M, predictor {sum(p.numel() for p in m.pred.parameters()) / 1e6:.1f} M", flush=True)

    def save(step):
        tmp = ck / f"{a.tag}.tmp"
        torch.save(dict(model=m.state_dict(), opts=[o.state_dict() for o in opts], step=step, d=a.dim, enc=a.enc), tmp)
        tmp.replace(full)
        half = {k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}
        torch.save(dict(model=half, step=step, d=a.dim, enc=a.enc, args=vars(a)), ck / f"{a.tag}_fp16.pt")

    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        total, parts = loss_fn(m, *data.next(), a.lam, a.sum_loss)
        for o in opts:
            o.zero_grad(set_to_none=True)
        total.backward()
        for o in opts:
            o.step()
        if step % 100 == 0 or step == 1:
            rec = dict(step=step, total=total.item(), **{k: v.item() for k, v in parts.items()})
            log["train_log"].append(rec)
            if not np.isfinite(rec["total"]):
                raise SystemExit(f"loss is not finite at step {step}")
            if step % 500 == 0 or step == 1:
                print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items())
                      + f"  {(step - start) / (time.time() - t0):.1f} it/s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ev = dict(step=step, minutes=(time.time() - t0) / 60, **evaluate(m, tr, va, fit))
            log["evals"].append(ev)
            log["status"] = "done" if step == a.steps else "running"
            print("EVAL " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in ev.items()), flush=True)
            (rs / f"{a.tag}.json").write_text(json.dumps(log, indent=1))
            save(step)
    print(f"END {a.tag}: {(time.time() - t0) / 60:.0f} min, peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
