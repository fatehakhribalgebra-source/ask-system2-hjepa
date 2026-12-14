"""The content-geometry paper's first-person maze recipe (arXiv 2611.35007, Slow SVReg), with the SV / SIG split. 14 Dec 2026.

NO DINOv2: the encoder is trained from scratch on the 224 px frames. Settings of the paper's Medium column (Table 6, C.2):
  encoder    pre-activation ResNet, 5 stages, BatchNorm, flatten readout (system2/slow_svreg.Encoder), D = 128
             (the paper does not give the stem or the widths: this is the repo's version)
  predictor  block-causal transformer, depth 6, 3-frame history, 10-d action embedding; gated residual, c0 = 0.1
  training   20k steps x batch 32, Adam lr 1e-3 (encoder), AdamW 5e-4 (predictor), no schedule, no stop-gradient
  Slow SVReg lambda = 10, slow channels = last 1/8, weight 1 / lambda
Ours, on top of it: z = [ z_sv 64 | z_sig 64 ]. SVReg and the slow channels (last 1/8 = 8 dims) act on z_sv, 0.09 * SIGReg
on z_sig, and the split term
  lam_kl * KL( p(z_sv, z_sig) || p(z_sv) p(z_sig) ) = the mutual information of the halves, Gaussian form:
           1/2 ( logdet C_sv + logdet C_sig - logdet C ),  C = correlation matrix of the 128 dims
A batch of 32 x 4 = 128 frames cannot give a 128-dim covariance, so C is a running average over batches (decay 0.99) and
the gradient goes through the current batch. It sees linear dependence only. No top-k floor.
Image only, no proprio. Data: Large with objects, 200k states (the paper: Medium, no objects, 20k frames from one drive).

--no-split is the control: the paper's own loss on all 128 dims (z_sig is then simply the second half of one latent).
python experiments/pointmaze_ego/train_split_paper.py --tag paper
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np
import torch
import torch.nn as nn

import experiments.pointmaze_ego.train_split as ts

ts.D, ts.D_SV, ts.K_SLOW = 128, 64, 8                            # before train_split_lab copies them
import experiments.pointmaze_ego.train_split_lab as lab
from system2.slow_svreg import Encoder, GatedResidualPredictor, slowness, svreg


class PaperSplit(nn.Module):
    def __init__(self, c0=0.1):
        super().__init__()
        self.head = Encoder(ts.D, norm="bn", readout="flatten", img=224)
        self.head.proj = nn.Linear(256 * 4 * 4, ts.D)            # at 224 px the last grid is 4 x 4; Encoder rounds it down to 3
        self.pred = GatedResidualPredictor(ts.D, ts.SKIP * 2, act_emb=10, depth=6, width=384, heads=6, hist=ts.H - 1, c0=c0)

    def encode(self, px, _=None):
        """px: (..., 224, 224, 3), 0..255 -> (..., 128)"""
        lead = px.shape[:-3]
        x = px.reshape(-1, 224, 224, 3).permute(0, 3, 1, 2) / 255
        return self.head(x).reshape(*lead, ts.D)


class PixelSplit(lab.Split):
    """frames read from the H5 shards, one by one (h5py's strided slicing is ~40x slower)."""

    def __init__(self, d):
        d = ROOT / d
        self._shards(d)
        super().__init__(d, tokens=False)

    def _shards(self, d):
        import json
        self.h = [h5py.File(d / s, "r") for s in json.load(open(d / "dino_s14_g2.json"))["shards"]]
        self.where = [(h, int(o)) for h in self.h for o in h["ep_offset"][:]]

    def tokens(self, e):
        h, o = self.where[int(e)]
        px = h["pixels"]
        return torch.from_numpy(np.stack([px[o + t * ts.SKIP] for t in range(lab.T)]))


def make(a):
    model = PaperSplit(c0=a.c0).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.head.parameters(), lr=a.enc_lr), torch.optim.AdamW(model.pred.parameters(), lr=a.lr)
    return model, lab.Opts(opt)


class GaussKL:
    """KL(p(sv,sig) || p(sv)p(sig)) for Gaussians, in nats, from running moments; gradient through the current batch."""

    def __init__(self, decay=0.99, ridge=1e-3):
        self.decay, self.ridge, self.m, self.S, self.n = decay, ridge, None, None, 0

    def __call__(self, z):
        z = z.double()
        m, S = z.mean(0), z.T @ z / len(z)
        if self.m is None:
            self.m, self.S = torch.zeros_like(m).detach(), torch.zeros_like(S).detach()
        self.n += 1
        d, w = self.decay, 1 / (1 - self.decay ** self.n)         # bias-corrected running average
        mr, Sr = d * self.m + (1 - d) * m, d * self.S + (1 - d) * S
        self.m, self.S = mr.detach(), Sr.detach()
        C = w * Sr - w * w * torch.outer(mr, mr)
        s = C.diagonal().clamp(min=1e-12).sqrt()
        C = C / torch.outer(s, s) + self.ridge * torch.eye(len(s), device=z.device, dtype=z.dtype)
        k, ld = ts.D_SV, lambda M: 2 * torch.linalg.cholesky(M).diagonal().log().sum()
        kl = 0.5 * (ld(C[:k, :k]) + ld(C[k:, k:]) - ld(C))
        g = 1 / ((1 - d) * w)                                     # undo the (1 - decay) shrinkage of the gradient
        return (kl.detach() + g * (kl - kl.detach())).float()


def with_kl(base, lam_kl, warm):
    """base loss + lam_kl * KL; the KL is only measured for the first `warm` steps, while the moments fill."""
    state = dict(kl=None, model=None)

    def loss(model, f, p, act, lam_sv, beta, lam_sig):
        if state["model"] is not model:                           # a restart begins with fresh moments
            state.update(kl=GaussKL(), model=model)
        keep = {}
        enc = model.encode
        model.encode = lambda *x: keep.setdefault("z", enc(*x))
        total, parts = base(model, f, p, act, lam_sv, beta, lam_sig)
        del model.encode
        kl = state["kl"](keep["z"].float().reshape(-1, ts.D))
        return (total + lam_kl * kl if state["kl"].n > warm else total), dict(parts, kl=kl)
    return loss


def paper_loss(model, f, p, act, lam_sv, beta, lam_sig):
    """the paper's loss on the whole latent (control)."""
    with torch.autocast("cuda", torch.bfloat16):
        z = model.encode(f, p)
        zh = model.pred(z[:, :-1], act)
    z, zh = z.float(), zh.float()
    pred = (zh - z[:, 1:]).pow(2).sum(-1).mean()
    sv, slow = svreg(z.reshape(-1, ts.D), 256), slowness(z[..., -ts.D // 8:])
    return pred + lam_sv * sv + beta * slow, dict(pred=pred, svreg=sv, slow=slow, gate_c=model.pred.c.abs().mean())


def more_args(ap):
    ap.add_argument("--enc-lr", type=float, default=1e-3)
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--lam-kl", type=float, default=0.1, help="0 = no KL term")
    ap.add_argument("--kl-warm", type=int, default=200)
    ap.set_defaults(tag="paper", batch=32, steps=20000, pool=600, swap=2)


if __name__ == "__main__":
    lab.Split, lab.make, lab.TOK, lab.POOL_DTYPE = PixelSplit, make, (224, 224, 3), torch.uint8
    if "--no-split" in sys.argv:
        lab.loss_fn = paper_loss
    else:
        import argparse
        q = argparse.ArgumentParser(add_help=False)
        more_args(q)
        k = q.parse_known_args()[0]
        if k.lam_kl > 0:
            lab.loss_fn = with_kl(ts.loss_fn, k.lam_kl, k.kl_warm)
    lab.main(more_args)
