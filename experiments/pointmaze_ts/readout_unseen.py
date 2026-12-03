"""Did the long many-maze training lose the ball, or only bend the latent? (3 Dec 2026)

train_many.py reads xy from the latent with a LINEAR readout. Its 'where wrong' rose from 0.4 % (step 5k) to 23 % (100k)
while prediction improved. A latent laid out by the way round the walls is not linear in xy, so a linear readout would fail
there without anything being lost. Here: linear readout and a small MLP, both fitted on the same TRAINING mazes (early
stopping on other training mazes), tested on the 40 random unseen mazes, with the same 5-step prediction.
python experiments/pointmaze_ts/readout_unseen.py -> results/pointmaze_ts/many_mazes/readout_unseen.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from experiments.pointmaze_ts.train_many import DATA, Frames, encode
from experiments.pointmaze_ts.ts_world import ROOT, World

W = World(); wm = W.wm; dv = W.device
tr, te = Frames("train", W), Frames("test", W)
rnd = torch.as_tensor(np.array([n not in ("original", "closed", "shortcut", "new") for n in te.names]), device=dv)[te.maze]
E = torch.nonzero(rnd)[:, 0]


def frames(fr, e):
    T = fr.S.shape[1]
    return e.repeat_interleave(T), torch.arange(T, device=dv).repeat(len(e))


def xy(fr, e, t):
    return torch.as_tensor(fr.S, device=dv).float()[e, t, :2]


def fit_linear(z, y):
    mu = z.double().mean(0); X = torch.cat([z.double() - mu, torch.ones(len(z), 1, device=dv)], 1)
    w = torch.linalg.solve(X.T @ X + torch.eye(X.shape[1], device=dv), X.T @ y.double())
    return lambda q: (torch.cat([q.double() - mu, torch.ones(len(q), 1, device=dv)], 1) @ w).float()


def fit_mlp(z, y, zv, yv, steps=6000):
    torch.manual_seed(0)
    mu, sd = z.mean(0), z.std() + 1e-6; c = y.mean(0)
    m = torch.nn.Sequential(torch.nn.Linear(z.shape[1], 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, 2)).to(dv)
    o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
    best, keep = np.inf, None
    for i in range(1, steps + 1):
        b = torch.randint(0, len(z), (1024,), device=dv)
        loss = torch.nn.functional.smooth_l1_loss(m((z[b] - mu) / sd) + c, y[b])
        o.zero_grad(); loss.backward(); o.step(); s.step()
        if i % 250 == 0:
            with torch.no_grad():
                v = (m((zv - mu) / sd) + c - yv).norm(dim=1).mean().item()
            if v < best:
                best, keep = v, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(keep); m.requires_grad_(False)
    return lambda q: m((q - mu) / sd) + c


def score(read, z, y):
    e = (read(z) - y).norm(dim=1)
    return dict(median=round(e.median().item(), 3), wrong=round((e > 0.75).float().mean().item(), 3))


def run(name):
    wm.eval()
    # 800 training mazes to fit, 100 others to stop; 5 episodes x 20 frames each
    e_fit = torch.nonzero(tr.maze < 800)[:, 0]; e_val = torch.nonzero((tr.maze >= 800) & (tr.maze < 900))[:, 0]
    D = {}
    for k, fr, e in (("fit", tr, e_fit), ("val", tr, e_val), ("test", te, E)):
        ee, tt = frames(fr, e); D[k] = (encode(wm, fr, ee, tt), xy(fr, ee, tt))
    with torch.no_grad():
        p = []
        for i in range(0, len(E), 128):
            b = E[i:i + 128]
            with torch.autocast("cuda", torch.bfloat16):
                o, _ = wm.rollout(dict(visual=te.images(b, torch.zeros_like(b))[:, None], proprio=te.prop[b, :1]), te.act[b, :5])
            p.append(o["visual"][:, -1].flatten(1).float())
        p = torch.cat(p)
    end = xy(te, E, torch.full_like(E, 5)); start = xy(te, E, torch.zeros_like(E))
    z5 = encode(wm, te, E, torch.full_like(E, 5))
    R = {}
    for k, f in (("linear", fit_linear(*D["fit"])), ("mlp", fit_mlp(*D["fit"], *D["val"]))):
        R[k] = dict(where=score(f, *D["test"]), end_seen=score(f, z5, end), end_predicted_5_steps=score(f, p, end))
    R["stay_put_error"] = round((start - end).norm(dim=1).median().item(), 3)
    print("READ", name, json.dumps(R), flush=True)
    return R


parts = dict(projector=wm.encoder.projector, predictor=wm.predictor, action=wm.action_encoder, proprio=wm.proprio_encoder)
out = {"released model": run("released model")}
for tag in ("short_f05", "long_f05"):
    st = torch.load(DATA / "runs" / tag / "ckpt.pt", map_location="cpu", weights_only=False)
    for k, m in parts.items():
        m.load_state_dict(st["model"][k])
    out[f"{tag} (step {st['step']})"] = run(tag)
(ROOT / "results" / "pointmaze_ts" / "many_mazes" / "readout_unseen.json").write_text(json.dumps(out, indent=1))
