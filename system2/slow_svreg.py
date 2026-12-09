"""Slow SVReg world model (Ren, Wang, Hoang, Kuang, LeCun 2026, "The Content-Geometry Tradeoff in World Models").

Trained end to end from pixels, WITHOUT stop-gradient:
  loss = pred + lam * SVReg(z) + beta * slow(b)
  pred   : || z_hat_{t+1} - z_{t+1} ||^2, the target z_{t+1} keeps its gradient (no SG, no EMA).
  SVReg  : E_u [ max(0, 1 - std_t(z . u))^2 ],  u ~ Unif(S^{D-1})                      (paper eq. 1)
  slow   : E_t ||b_{t+1} - b_t||^2 / (2 tr Var(b)),  b = last 1/8 of the latent            (paper eq. 2)
  predictor: gated residual  z_hat_{t+1} = z_t + c * f(z_<=t, a_t),  c per dimension, c0 = 0.1  (paper eq. 3)

Architecture as the paper's Cube / PushT column of Table 6: pre-activation ResNet (5 stages) with GroupNorm, GeM
pooling, latent D=384; predictor = block-causal transformer (depth 6) over a 3-frame history, with a 10-d action
embedding concatenated to each latent.

Map checks (paper Sec. 3, App. C.5), all on held-out episodes: ridge readouts (content), jaggedness J with a 9-step
moving average (geometry, 1 = smooth), cost-to-goal rho (Spearman of latent L2 vs true state distance) and the
participation ratio (effective dimension).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------------------------- encoder
def _norm(kind, c, groups=8):
    return nn.BatchNorm2d(c) if kind == 'bn' else nn.GroupNorm(groups, c)


class PreActBlock(nn.Module):
    def __init__(self, cin, cout, stride, groups=8, norm='gn'):
        super().__init__()
        self.n1 = _norm(norm, cin, groups)
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n2 = _norm(norm, cout, groups)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.skip = None if (stride == 1 and cin == cout) else nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        h = F.gelu(self.n1(x))
        s = x if self.skip is None else self.skip(h)
        h = self.c1(h)
        h = self.c2(F.gelu(self.n2(h)))
        return s + h


class GeM(nn.Module):
    """Generalised mean pooling; p initialised at 1 (= average pooling), as the paper does on PushT."""

    def __init__(self, p=1.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, x):
        p = self.p.clamp(min=1.0)
        return x.clamp(min=self.eps).pow(p).mean((-2, -1)).pow(1.0 / p)


class Encoder(nn.Module):
    """Pre-activation ResNet, 5 stages (each halves the resolution), linear to D.

    Paper Table 6: Cube / PushT = GroupNorm + GeM readout (the default here); mazes and Reacher = BatchNorm + flatten
    readout (norm='bn', readout='flatten'; GroupNorm failed on the mazes in their pilots). `img` is needed for flatten.
    """

    def __init__(self, D=384, widths=(32, 64, 128, 256, 256), stem_stride=2, norm='gn', readout='gem', img=224):
        super().__init__()
        # stride-2 stem: the paper does not give the stem; at 224 px a stride-1 stem made each step ~4x slower
        self.stem = nn.Conv2d(3, widths[0], 4 if stem_stride == 2 else 3, stem_stride, 1, bias=False)
        blocks, cin = [], widths[0]
        for w in widths:
            blocks += [PreActBlock(cin, w, 2, norm=norm), PreActBlock(w, w, 1, norm=norm)]
            cin = w
        self.blocks = nn.Sequential(*blocks)
        self.norm = _norm(norm, cin)
        self.readout = readout
        if readout == 'flatten':
            side = img // stem_stride // 2 ** len(widths)
            assert side >= 1, f'image {img} too small for stem stride {stem_stride} and {len(widths)} stages'
            self.pool = nn.Flatten()
            self.proj = nn.Linear(cin * side * side, D)
        else:
            self.pool = GeM(1.0)
            self.proj = nn.Linear(cin, D)

    def forward(self, x):                       # x: (N, 3, H, W) float in [0, 1]
        h = self.blocks(self.stem(x * 2 - 1))
        h = F.gelu(self.norm(h))
        return self.proj(self.pool(F.relu(h) if self.readout == 'gem' else h))


class ViTTinyEncoder(nn.Module):
    """H-JEPA / LeWM level-1 encoder: HF ViT-tiny (192-d, 12 layers, patch 14, 224 px), CLS token, then a projector.

    The projector is a fresh Linear-GELU-Linear without BatchNorm (the paper found BatchNorm lowered SVReg on PushT;
    H-JEPA's own projector uses BatchNorm). `init_ckpt`: an H-JEPA `*_object.ckpt`; its level-1 ViT weights are
    loaded (e.g. the released OGBench-Cube model, which has seen a robot arm at 224 px, frameskip 5).
    """

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, D=384, init_ckpt=None, hidden=2048):
        super().__init__()
        import pathlib
        import sys
        hj = str(pathlib.Path(__file__).resolve().parents[1] / 'H-JEPA' / 'h_jepa')
        if hj not in sys.path:
            sys.path.insert(0, hj)
        from models.encoders.hf_vit import create_hf_vit
        self.vit = create_hf_vit('tiny', patch_size=14, image_size=224)
        if init_ckpt:
            m = torch.load(init_ckpt, map_location='cpu', weights_only=False)
            self.vit.load_state_dict(m.jepas[0].encoder.encoder.state_dict(), strict=True)
            del m
        self.proj = nn.Sequential(nn.Linear(192, hidden), nn.GELU(), nn.Linear(hidden, D))
        self.register_buffer('mean', torch.tensor(self.MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(self.STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):                       # x: (N, 3, H, W) float in [0, 1]
        h = self.vit(pixel_values=(x - self.mean) / self.std, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        return self.proj(h)


# --------------------------------------------------------------------------------------------------------- predictor
class CausalBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        h = self.n1(x)
        x = x + self.att(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class GatedResidualPredictor(nn.Module):
    """z_hat_{t+1} = z_t + c * f(z_<=t, a_t). One token per frame, causal attention over the history."""

    def __init__(self, D, act_dim, act_emb=10, depth=6, width=384, heads=6, hist=3, c0=0.1, gated=True):
        super().__init__()
        self.act = nn.Linear(act_dim, act_emb)
        self.inp = nn.Linear(D + act_emb, width)
        self.pos = nn.Parameter(torch.zeros(1, hist, width))
        self.blocks = nn.ModuleList([CausalBlock(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, D)
        self.gated = gated
        self.c = nn.Parameter(torch.full((D,), float(c0))) if gated else None
        self.hist = hist

    def forward(self, z, a):                    # z: (B, T, D), a: (B, T, A) -> prediction of z_{t+1} at each t
        B, T, _ = z.shape
        x = self.inp(torch.cat([z, self.act(a)], -1)) + self.pos[:, :T]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=z.device), 1)
        for blk in self.blocks:
            x = blk(x, mask)
        f = self.out(self.norm(x))
        return z + self.c * f if self.gated else f


# ------------------------------------------------------------------------------------------------------------ losses
def svreg(z, n_dirs=256):
    """Sliced variance floor. z: (N, D) samples (all frames of the batch)."""
    u = F.normalize(torch.randn(z.shape[1], n_dirs, device=z.device, dtype=z.dtype), dim=0)
    std = (z @ u).std(0)
    return F.relu(1 - std).pow(2).mean()


def spectral_floor(z, top=None):
    """The same one-sided floor, std >= 1, on EVERY eigen-direction of the batch covariance (needs N > D).

    Why: in D dims a random slice sees ~1/D of every principal component's variance, so one inflated direction lifts
    all slices over the floor (on the kitchen, D=384: 5 PCs alive, 379 at std 0.01, SVReg loss ~0). This version
    checks the directions the sliced estimator cannot see.
    top=m: floor only the m largest eigen-directions (at least m directions alive; the rest may still shrink, so
    unpredictable noise directions are not forced up to std 1 -- forcing all of them made the latent jagged, J ~5.5).
    """
    zc = (z - z.mean(0)).float()
    cov = zc.T @ zc / (len(z) - 1)
    ev = torch.linalg.eigvalsh(cov + 1e-6 * torch.eye(cov.shape[0], device=z.device))     # ascending
    if top:
        ev = ev[-top:]
    return F.relu(1 - ev.clamp(min=0).sqrt()).pow(2).mean()


def sigreg(z, n_dirs=256, knots=17, t_max=3.0):
    """SIGReg (LeJEPA, Balestriero & LeCun 2025; used by H-JEPA): along random directions the 1-d projections should
    be standard normal. Epps-Pulley statistic: N * int w(t) |phi_emp(t) - exp(-t^2/2)|^2 dt, w(t) = exp(-t^2/2),
    t in [0, t_max] (the statistic is even in t). Two-sided, unlike the SVReg floor: it also pulls large or
    non-Gaussian directions back. z: (N, D)."""
    z = z.float()
    u = F.normalize(torch.randn(z.shape[1], n_dirs, device=z.device), dim=0)
    p = z @ u                                                    # (N, M)
    t = torch.linspace(0, t_max, knots, device=z.device)
    xt = p[..., None] * t                                        # (N, M, K)
    gauss = torch.exp(-0.5 * t ** 2)
    err = (xt.cos().mean(0) - gauss).pow(2) + xt.sin().mean(0).pow(2)
    return torch.trapezoid(err * gauss, t, dim=-1).mean() * len(z)


def slowness(b):
    """Variance-normalised slowness on the slow channels. b: (B, T, k)."""
    diff = (b[:, 1:] - b[:, :-1]).pow(2).sum(-1).mean()
    var = b.reshape(-1, b.shape[-1]).var(0).sum()
    return diff / (2 * var + 1e-6)


class SlowSVReg(nn.Module):
    def __init__(self, act_dim, D=384, hist=3, lam=30.0, beta=None, slow_frac=1 / 8, c0=0.1, gated=True,
                 n_dirs=256, pred_depth=6, encoder='resnet', init_ckpt=None, floor='sliced', vjepa_k=16,
                 lora_rank=16, grid=2):
        super().__init__()
        self.floor = floor
        self.in_dims = 3                        # trailing dims of one input: (3, H, W) images
        if encoder == 'vjepa_lora':             # input = cached V-JEPA 2.1 tokens after block vjepa_k: (196, 1024)
            from system2.vjepa_encoder import load_encoder
            from system2.vjepa_upper import UpperEncoder
            full = load_encoder()
            self.enc = UpperEncoder(full, vjepa_k, D, lora_rank=lora_rank, grid=grid)
            del full
            torch.cuda.empty_cache()
            self.in_dims = 2
        elif encoder == 'vjepa_frozen':         # input = cached pooled output of the frozen V-JEPA (paper's two-stage)
            f = 1024 * grid * grid
            self.enc = nn.Sequential(nn.Linear(f, 2048), nn.GELU(), nn.Linear(2048, D))
            self.in_dims = 1
        else:
            self.enc = ViTTinyEncoder(D, init_ckpt) if encoder == 'vit_tiny' else Encoder(D)
        self.pred = GatedResidualPredictor(D, act_dim, depth=pred_depth, hist=hist, c0=c0, gated=gated)
        self.lam = lam
        self.beta = (1.0 / lam) if beta is None else beta        # Table 6: slow-channel weight 1/lambda
        self.k_slow = max(1, int(round(D * slow_frac)))
        self.n_dirs = n_dirs
        self.D = D

    def encode(self, x):                        # x: (..., 3, H, W) or (..., N, C) tokens -> (..., D)
        k = self.in_dims
        lead = x.shape[:-k]
        return self.enc(x.reshape(-1, *x.shape[-k:])).reshape(*lead, self.D)

    def loss(self, frames, actions):
        """frames: (B, T+1, 3, H, W); actions: (B, T, A) with actions[:, t] taken between frame t and t+1."""
        z = self.encode(frames)                 # no stop-gradient anywhere
        zh = self.pred(z[:, :-1], actions)
        pred = (zh - z[:, 1:]).pow(2).sum(-1).mean()
        zf = z.reshape(-1, self.D)
        if self.floor == 'spectral':
            reg = spectral_floor(zf)
        elif self.floor == 'sigreg':             # H-JEPA (T, N, D) grouping: one test per timestep, M = 1024
            reg = torch.stack([sigreg(z[:, t], 1024) for t in range(z.shape[1])]).mean()
        elif self.floor.startswith('top'):
            reg = spectral_floor(zf, top=int(self.floor[3:]))
        else:
            reg = svreg(zf, self.n_dirs)
        slow = slowness(z[..., -self.k_slow:]) if self.beta > 0 else z.new_zeros(())
        total = pred + self.lam * reg + self.beta * slow
        return total, {'pred': pred.item(), 'svreg': reg.item(), 'slow': slow.item(),
                       'gate': self.pred.c.abs().mean().item() if self.pred.gated else 1.0}


# -------------------------------------------------------------------------------------------------------- map checks
def ridge_r2(Xtr, Ytr, Xte, Yte, alphas=(1e-2, 1e-1, 1, 10, 100, 1000)):
    """Ridge readout, alpha chosen on the last 20% of the fit rows; R^2 per output column on the test rows."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    k = int(0.8 * len(Xtr))

    def fit(X, Y, al):
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        return Vt.T @ np.diag(S / (S ** 2 + al)) @ U.T @ (Y - ym)

    def r2(p, Y):
        return 1 - ((p - Y) ** 2).sum(0) / (((Y - Y.mean(0)) ** 2).sum(0) + 1e-9)

    best = max(alphas, key=lambda al: r2(Xtr[k:] @ fit(Xtr[:k], Ytr[:k], al) + ym, Ytr[k:]).mean())
    return r2(Xte @ fit(Xtr, Ytr, best) + ym, Yte)


def jaggedness(z, win=9):
    """J = path length / path length after a `win`-step moving average (1 = smooth). z: (T, D), T > win."""
    if len(z) <= win + 1:
        return float('nan')
    c = np.cumsum(np.vstack([np.zeros((1, z.shape[1])), z.astype(np.float64)]), 0)
    zs = (c[win:] - c[:-win]) / win                      # 'valid' moving average over all dimensions at once
    return float(np.linalg.norm(np.diff(z, axis=0), axis=1).sum() / (np.linalg.norm(np.diff(zs, axis=0), axis=1).sum() + 1e-9))


def participation_ratio(z):
    """(sum mu)^2 / sum mu^2 of the covariance eigenvalues = tr(C)^2 / ||C||_F^2, via the smaller Gram matrix."""
    x = (z - z.mean(0)).astype(np.float64)
    G = x.T @ x if x.shape[1] <= x.shape[0] else x @ x.T
    return float(np.trace(G) ** 2 / ((G ** 2).sum() + 1e-12))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def cost_to_goal_rho(z, s, n_pairs=20000, seed=0):
    """Spearman of latent L2 vs true state L2 over random frame pairs."""
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(z), n_pairs), rng.integers(0, len(z), n_pairs)
    return spearman(np.linalg.norm(z[i] - z[j], axis=1), np.linalg.norm(s[i] - s[j], axis=1))
