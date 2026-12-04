"""Level 2 built as in H-JEPA, over the frozen many-maze level 1 (checkpoints/ts_many/long_f05.pt).

H-JEPA's own classes with the settings of config/train/ant_hjepa_l2.yaml (level2): stride 2, latent_mlp encoder on level 1's embedding
(picture + speed), learned 4-number macro-action (SequenceEncoder over level 1's action embeddings), AdaLN predictor (history 3, depth 5),
MSE to the next embedding without stop-gradient + 0.09 x SIGReg, queue of 4,000 macro-actions for the planner.
Not as in H-JEPA: level 1 is frozen; larger learning rate (only level 2 learns, from scratch); --within adds the same SIGReg on the latents
minus their maze's mean (x sqrt 2), so that the ball cannot be dropped in favour of 'which maze is this'.

python l2_hjepa.py --within 0 | 1  -> l2_hjepa_w<within>.pt, .json    (test on 40 mazes never trained on, as slow_many.py)
"""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "C:/hjepa")
import numpy as np
import torch
import torch.nn.functional as F

HERE, HJ, STRIDE = Path(__file__).resolve().parent, "C:/hjepa/H-JEPA/h_jepa", 2
CLASH = ("models", "loss", "utils")                                 # package names both code bases use


@contextlib.contextmanager
def hjepa_modules():
    """H-JEPA and the PointMaze code both have top-level 'models' and 'utils': swap them in only while building"""
    mine = lambda k: k.split(".")[0] in CLASH
    old = {k: sys.modules.pop(k) for k in list(sys.modules) if mine(k)}; sys.path.insert(0, HJ)
    try:
        yield
    finally:
        sys.path.remove(HJ)
        for k in [k for k in sys.modules if mine(k)]:
            del sys.modules[k]
        sys.modules.update(old)


def build(in_dim, act_dim, D=384):
    with hjepa_modules():
        from loss import SIGReg
        from models.encoders.encoders import build_latent_mlp_encoder
        from models.encoders.seq_encoder import SequenceEncoder
        from models.jepa import JEPA, ProjectedEncoder, ProjectedPredictor
        from models.module import Embedder, build_projector
        from models.predictors.predictors import ARPredictor
        enc, hid = build_latent_mlp_encoder(dict(input_dim=in_dim, hidden_dim=384, final_ln=False, output_dim=D))
        pred = ProjectedPredictor(ARPredictor(num_frames=3, input_dim=D, output_dim=hid, depth=5, heads=12, mlp_dim=1536, dim_head=64, dropout=0.1, emb_dropout=0.0, hidden_dim=224),
                                  build_projector(dict(type="mlp"), input_dim=hid, output_dim=D))
        m = JEPA(encoder=ProjectedEncoder(enc), predictor=pred, action_embed=Embedder(patch_embed=False, input_dim=4, emb_dim=D),
                 action_encoder=SequenceEncoder(output_dim=4, input_dim=act_dim, max_chunk=STRIDE + 1), level=2, action_queue_size=4000, temporal_stride=STRIDE, temporal_window_size=1, target_length=4)
        return m, SIGReg()


def encode2(m, e1):
    """level-1 embeddings (..., in_dim) -> level-2 latents (..., 384)"""
    return m.encoder(e1.reshape(-1, e1.shape[-1])).reshape(*e1.shape[:-1], -1)


def macro(m, a1):
    """level-1 action embeddings (B, T, STRIDE, act_dim) -> macro-actions (B, T, 4)"""
    return m.action_encoder(a1)


@torch.no_grad()
def level1_data(wm, fr, bs=256):
    """(episodes, T, in_dim) embeddings (picture + speed) and (episodes, T, act_dim) action embeddings of level 1"""
    E, T = fr.S.shape[:2]; T = min(T, fr.act.shape[1]); dv = fr.prop.device
    e, t = torch.arange(E, device=dv).repeat_interleave(T), torch.arange(T, device=dv).repeat(E); Z, A = [], []
    for i in range(0, len(e), bs):
        q, s = e[i:i + bs], t[i:i + bs]
        with torch.autocast("cuda", torch.bfloat16):
            z = wm.encode(dict(visual=fr.images(q, s)[:, None], proprio=fr.prop[q, s][:, None]), fr.act[q, s][:, None])
        z = z[:, 0, 0].float(); Z.append(z[:, :-wm.action_dim]); A.append(z[:, -wm.action_dim:])
    return torch.cat(Z).unflatten(0, (E, T)), torch.cat(A).unflatten(0, (E, T))


def test(m, D, tr, te, Z, Zt, At):
    from experiments.pointmaze_ts.slow_many import geometry, reader
    from experiments.pointmaze_ts.train_many import DATA
    m.eval(); dv = Z.device; T = Zt.shape[1]
    rnd = [i for i, n in enumerate(te.names) if str(n).startswith("rand")]; per = len(te.S) // len(te.names); E = torch.as_tensor(np.concatenate([np.arange(i * per, (i + 1) * per) for i in rnd]), device=dv)
    xy = lambda fr: torch.as_tensor(fr.S, device=dv).float()[:, :T, :2]; y = xy(te)[E]
    with torch.no_grad():
        enc = lambda x: torch.cat([encode2(m, q) for q in x.split(500)]); ztr, zu = enc(Z), enc(Zt[E])
    a, b = tr.maze < 800, (tr.maze >= 800) & (tr.maze < 900); Y = xy(tr)
    rd = reader(ztr[a].flatten(0, 1), Y[a].flatten(0, 1), ztr[b].flatten(0, 1), Y[b].flatten(0, 1))
    with torch.no_grad():
        err = (rd(zu.flatten(0, 1)) - y.flatten(0, 1)).norm(dim=1); R = dict(where_median=round(err.median().item(), 3), where_wrong=round((err > 0.75).float().mean().item(), 3))
        walls = np.load(DATA / "test.npz")["walls"][rnd]; pos = te.S[E.cpu().numpy()][:, :T, :2].reshape(len(rnd), -1, 2)
        R |= geometry(zu.cpu().numpy().reshape(len(rnd), -1, zu.shape[-1]), pos, walls)
        u = macro(m, torch.stack([At[E, 0:2], At[E, 2:4]], 1)); h = zu[:, :1]                                                  # 2 big steps = 20 env steps, from one image
        for k in range(2):
            h = torch.cat([h, m.predict(h, m.action_embed(u[:, :k + 1]))[:, -1:]], 1)
        e = (rd(h[:, 2]) - y[:, 4]).norm(dim=1); R |= dict(predict20_median=round(e.median().item(), 3), predict20_wrong=round((e > 0.75).float().mean().item(), 3), does_not_move=round((y[:, 0] - y[:, 4]).norm(dim=1).median().item(), 3))
        s = zu.reshape(len(rnd), -1, zu.shape[-1]); R |= dict(std_all=round(zu.flatten(0, 1).std(0).mean().item(), 3), std_in_maze=round((s - s.mean(1, True)).pow(2).mean((0, 1)).sqrt().mean().item(), 3))
    return R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--within", type=float, default=0); ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--weight", type=float, default=0.09); ap.add_argument("--tag", default="")
    a = ap.parse_args(); name = f"l2_hjepa_w{a.within:g}{a.tag}"; t0 = time.time()
    from experiments.pointmaze_ts.dream_maps import Dreamer
    from experiments.pointmaze_ts.train_many import Frames
    from experiments.pointmaze_ts.ts_world import ROOT
    D = Dreamer(ROOT / "checkpoints" / "ts_many" / "long_f05.pt"); dv = D.dv; torch.manual_seed(0); tr, te = Frames("train", D.W), Frames("test", D.W)
    (Z, A), (Zt, At) = level1_data(D.wm, tr), level1_data(D.wm, te); print(f"level-1 embeddings {tuple(Z.shape)}, action embeddings {tuple(A.shape)} {time.time() - t0:.0f}s", flush=True)
    m, sig = build(Z.shape[-1], A.shape[-1]); m.to(dv).train(); sig.to(dv); opt = torch.optim.AdamW(m.parameters(), a.lr, weight_decay=1e-3); print(f"level 2: {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M parameters", flush=True)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / a.steps)))); T, n = Z.shape[1], 4; hist, acc, per = [], torch.zeros(3, device=dv), 8 if a.within else 1
    for s in range(1, a.steps + 1):
        mz = torch.randint(0, len(tr.names), (a.batch // per,), device=dv).repeat_interleave(per); e = mz * tr.eps + torch.randint(0, tr.eps, mz.shape, device=dv); o = torch.randint(0, T - STRIDE * n + 1, mz.shape, device=dv)
        t = o[:, None] + STRIDE * torch.arange(n, device=dv); x = Z[e[:, None], t]; c = A[e[:, None, None], t[:, :3, None] + torch.arange(STRIDE, device=dv)]
        with torch.autocast("cuda", torch.bfloat16):
            z = encode2(m, x); u = macro(m, c); m._update_latent_action_queue(u.float()); zh = m.predict(z[:, :3], m.action_embed(u))
        z, zh = z.float(), zh.float(); pred = F.mse_loss(zh, z[:, 1:]); reg = sig(z.transpose(0, 1)); rin = z.new_zeros(())
        if a.within:
            g = z.unflatten(0, (-1, per)); rin = sig(((g - g.mean((1, 2), keepdim=True)) * 2 ** 0.5).flatten(0, 1).transpose(0, 1))
        loss = pred + a.weight * (reg + a.within * rin); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); acc += torch.stack([pred, reg, rin]).detach()
        if s % 3000 == 0:
            h = dict(step=s, **{k: round(v, 4) for k, v in zip(("pred", "sigreg", "sigreg_in_maze"), (acc / 3000).tolist())}); acc.zero_(); hist.append(h); print(h, f"{time.time() - t0:.0f}s", flush=True)
            if not np.isfinite(h["pred"]):
                raise RuntimeError("loss is not finite")
    torch.save(dict(model=m.state_dict(), in_dim=Z.shape[-1], act_dim=A.shape[-1], args=vars(a)), HERE / f"{name}.pt")
    R = test(m, D, tr, te, Z, Zt, At); (HERE / f"{name}.json").write_text(json.dumps(dict(args=vars(a), history=hist, test=R, wall_s=round(time.time() - t0)), indent=1)); print("RESULT", name, R, flush=True)


if __name__ == "__main__":
    main()
