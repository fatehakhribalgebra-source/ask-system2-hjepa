# Copied from experiments/pointmaze_ts/train_levels.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Step 3: two levels over the lab's frozen 40M PointMaze latent (machine B, 2 Dec 2026).

  fast level : head g_f (MLP 384 -> 2048 -> D) + gated-residual predictor over ONE model step (5 env steps),
               loss = pred + lam * SVReg                                  (SVReg on the fast level)
  slow level : head g_s + its own predictor over K model steps (default 4 = 20 env steps), action = the K
               concatenated model-step actions; loss = pred + lam * SVReg + (1/lam) * slowness(last 1/8)
                                                                          (Slow SVReg on the slow level)
No stop-gradient (as ask/worldmodel/slow_svreg.py). Input = cached train-split latents (data/ts_latents), so nothing big is
in RAM. 10 % of train episodes (the same dev split as eval_s2.load_map_data) are held out for the map checks.
Checkpoint every 15 min (atomic) and resume.

python experiments/pointmaze_ts/train_levels.py --level fast|slow [--steps 6000 --K 4 --D 384 --lam 30]
-> data/ts_levels/<name>/ckpt.pt, results/pointmaze_ts/levels/<name>.json (map checks), logs in stdout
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

from ask.system2.safe_runtime import Checkpointer, StepMeter, apply_limits
from ask.worldmodel.slow_svreg import (GatedResidualPredictor, cost_to_goal_rho, jaggedness, participation_ratio,
                                ridge_r2, slowness, svreg)


class Level(nn.Module):
    def __init__(self, act_dim, D=384, hist=3, lam=30.0, beta=0.0, slow_frac=1 / 8, in_dim=384):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(in_dim, 2048), nn.GELU(), nn.Linear(2048, D))
        self.pred = GatedResidualPredictor(D, act_dim, depth=6, hist=hist)
        self.lam, self.beta, self.D = lam, beta, D
        self.k_slow = max(1, int(round(D * slow_frac)))

    def encode(self, x):
        return self.head(x)

    def loss(self, x, a):
        z = self.head(x)                                       # (B, T+1, D)
        zh = self.pred(z[:, :-1], a)
        pred = (zh - z[:, 1:]).pow(2).sum(-1).mean()
        reg = svreg(z.reshape(-1, self.D))
        slow = slowness(z[..., -self.k_slow:]) if self.beta > 0 else z.new_zeros(())
        return pred + self.lam * reg + self.beta * slow, dict(pred=pred.item(), svreg=reg.item(), slow=slow.item())


def load(K):
    d = ROOT / "data" / "ts_latents"
    Z = np.load(d / "medium_train_z.npy", mmap_mode="r")
    S = np.load(d / "medium_train_state.npy", mmap_mode="r")
    EP = np.load(d / "medium_train_ep.npy")
    eps = np.unique(EP)
    T = (EP == eps[0]).sum()                                   # 20 model steps per episode
    Z = np.asarray(Z).reshape(len(eps), T, -1); S = np.asarray(S).reshape(len(eps), T, -1)
    # actions: (4000, 100, 2) env steps -> normalised (as the lab's dataset) -> (E, T, 10) per model step
    A = torch.load(ROOT / "data" / "ts_data" / "point_maze_medium_states" / "actions.pth").float().numpy()
    A = (A - A.reshape(-1, 2).mean(0)) / A.reshape(-1, 2).std(0)
    A = A[eps].reshape(len(eps), T, 5 * 2)
    if K > 1:                                                  # slow level: every K-th latent, K actions concatenated
        n = T // K
        Z, S = Z[:, ::K][:, :n], S[:, ::K][:, :n]
        A = A[:, :n * K].reshape(len(eps), n, K * 10)
    rng = np.random.default_rng(0)                             # same dev episodes as eval_s2.load_map_data
    dev = set(rng.choice(eps, int(len(eps) * 0.1), replace=False).tolist())
    is_dev = np.array([e in dev for e in eps])
    return Z.astype(np.float32), S.astype(np.float32), A.astype(np.float32), is_dev


@torch.no_grad()
def map_checks(model, Z, S, dev):
    dv = next(model.parameters()).device
    enc = lambda X: model.encode(torch.as_tensor(X, device=dv)).cpu().numpy()
    Ztr, Zte = enc(Z[~dev].reshape(-1, Z.shape[-1])), enc(Z[dev].reshape(-1, Z.shape[-1]))
    Str, Ste = S[~dev].reshape(-1, 4), S[dev].reshape(-1, 4)
    r2 = ridge_r2(Ztr[:20000], Str[:20000], Zte, Ste)
    Zd = Zte.reshape(dev.sum(), Z.shape[1], -1)
    J = float(np.nanmean([jaggedness(z) for z in Zd])) if Z.shape[1] > 10 else float("nan")
    return dict(r2_xy=round(float(r2[:2].mean()), 3), r2_vel=round(float(r2[2:].mean()), 3), J=round(J, 3),
                rho=round(cost_to_goal_rho(Zte, Ste[:, :2]), 3), PR=round(participation_ratio(Zte), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["fast", "slow"], required=True)
    ap.add_argument("--K", type=int, default=4, help="slow step in model steps")
    ap.add_argument("--D", type=int, default=384)
    ap.add_argument("--lam", type=float, default=30.0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after this many minutes (smoke test)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    apply_limits()
    torch.manual_seed(0)
    K = 1 if a.level == "fast" else a.K
    name = f"{a.level}_K{K}_D{a.D}_lam{a.lam:g}{a.tag}"
    Z, S, A, dev = load(K)
    print(f"[{name}] episodes {len(Z)} (dev {dev.sum()}), seq {Z.shape[1]}, act {A.shape[-1]}", flush=True)
    dv = torch.device("cuda")
    # hist = position-embedding length = longest training window
    model = Level(A.shape[-1], D=a.D, hist=Z.shape[1], lam=a.lam, beta=(1 / a.lam if a.level == "slow" else 0.0)).to(dv)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    ck = Checkpointer(ROOT / "data" / "ts_levels" / name / "ckpt.pt", every_min=15)
    st = ck.load()
    step = 0
    if st:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]
    meter = StepMeter(ROOT / "logs" / "jobs" / f"train_{name}.meter.json")
    tr = np.flatnonzero(~dev)
    Zt, At = torch.as_tensor(Z[tr], device=dv), torch.as_tensor(A[tr], device=dv)  # ~100 MB on GPU
    T = Z.shape[1]
    win = min(T, 8 if K == 1 else T)                           # training windows of length win (T+1 frames)
    t0 = time.time(); hist = []
    while step < a.steps:
        b = torch.randint(0, len(tr), (a.batch,), device=dv)
        s0 = torch.randint(0, T - win + 1, (1,)).item()
        x, act = Zt[b, s0:s0 + win], At[b, s0:s0 + win - 1]
        loss, parts = model.loss(x, act)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); step += 1; meter.step()
        if step % 200 == 0:
            hist.append(dict(step=step, loss=round(loss.item(), 4), **{k: round(v, 4) for k, v in parts.items()}))
            print(f"  step {step} {hist[-1]} {time.time() - t0:.0f}s", flush=True)
        ck.maybe_save(lambda: dict(model=model.state_dict(), opt=opt.state_dict(), step=step, args=vars(a)))
        if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
            print("[smoke] time limit", flush=True); break
    ck.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, args=vars(a)))
    model.eval()
    checks = map_checks(model, Z, S, dev)
    # the frozen lab latent itself, for reference
    from types import SimpleNamespace
    ref = map_checks(SimpleNamespace(encode=lambda x: x, parameters=lambda: iter([torch.zeros(1, device=dv)])), Z, S, dev)
    res = dict(name=name, level=a.level, K=K, steps=step, checks=checks, frozen_lab_latent=ref, history=hist,
               meter=meter.write(), wall_s=round(time.time() - t0, 1))
    out = ROOT / "results" / "pointmaze_ts" / "levels"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    print("RESULT", name, checks, "frozen:", ref, flush=True)


if __name__ == "__main__":
    main()
