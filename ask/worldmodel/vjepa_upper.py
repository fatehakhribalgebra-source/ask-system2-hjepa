# Copied from system2/vjepa_upper.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""V-JEPA 2.1 ViT-L split into a frozen lower part and an adapted upper part, for Slow SVReg fine-tuning.

lower(enc, frames, k): patch embedding (image path) + blocks[0:k], no grad -> tokens (B, N, 1024). Cached once.
UpperEncoder(enc, k, D, lora_rank): copies blocks[k:] and the final norm. With lora_rank > 0 (La-JEPA recipe,
arXiv 2611.08156: rank 16, alpha 32 on the last 8 blocks) the pretrained weights stay frozen and only LoRA adapters on
every Linear (qkv, proj, fc1, fc2) are trained; with lora_rank = 0 the whole upper part is trained. Tokens are pooled
on a g x g grid (La-JEPA: keeping spatial groups beats mean pooling in cluttered scenes) and projected to D by a fresh
Linear-GELU-Linear head. The EMA / stop-gradient of V-JEPA's own training is gone: the upper part is trained only by
the Slow SVReg objective (prediction without SG + floor + slowness).
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ask.worldmodel.vjepa_encoder import MEAN, STD


def _grid_args(enc, H, W):
    if not enc.handle_nonsquare_inputs:
        return dict(T=None, H_patches=None, W_patches=None)
    return dict(T=1, H_patches=H // enc.patch_size, W_patches=W // enc.patch_size)


@torch.no_grad()
def lower(enc, frames_uint8, k):
    """frames_uint8: (B, H, W, 3) uint8 -> tokens after block k-1, (B, N, 1024) float."""
    p = next(enc.parameters())
    x = frames_uint8.to(p.device).permute(0, 3, 1, 2).float().div_(255).unsqueeze(2)      # (B, 3, 1, H, W)
    x = (x - MEAN.to(x.device)) / STD.to(x.device)
    H, W = x.shape[-2:]
    g = _grid_args(enc, H, W)
    with torch.autocast('cuda', dtype=torch.float16):
        t = enc.patch_embed_img(x)
        if enc.modality_embedding:
            t = t + enc.img_mod_embed.repeat(t.shape[0], 1, 1)
        for blk in enc.blocks[:k]:
            t, _ = blk(t, mask=None, return_attn=False, mode='img', **g)
    return t.float()


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) B A x, with W, b frozen; B starts at zero so the start is the pretrained model."""

    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def add_lora(module, r, alpha):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r, alpha))
        else:
            add_lora(child, r, alpha)


class UpperEncoder(nn.Module):
    def __init__(self, enc, k, D=384, img_hw=(224, 224), hidden=2048, lora_rank=16, lora_alpha=32, grid=2,
                 grad_ckpt=True):
        super().__init__()
        self.blocks = nn.ModuleList([copy.deepcopy(b) for b in enc.blocks[k:]])
        self.norm = copy.deepcopy(enc.norms_block[-1])
        self.grid_args = _grid_args(enc, *img_hw)
        self.hw = (img_hw[0] // enc.patch_size, img_hw[1] // enc.patch_size)
        self.g, self.grad_ckpt = grid, grad_ckpt
        if lora_rank < 0:                       # fully frozen upper part (paper's "two-stage" trunk); only the head trains
            self.blocks.requires_grad_(False); self.norm.requires_grad_(False)
        elif lora_rank > 0:
            self.blocks.requires_grad_(False); self.norm.requires_grad_(False)
            for b in self.blocks:
                add_lora(b, lora_rank, lora_alpha)
        else:
            self.blocks.requires_grad_(True); self.norm.requires_grad_(True)
        w = self.norm.normalized_shape[0]
        self.head = nn.Sequential(nn.Linear(w * grid * grid, hidden), nn.GELU(), nn.Linear(hidden, D))

    def _blk(self, blk, x):
        return blk(x, mask=None, return_attn=False, mode='img', **self.grid_args)[0]

    def features(self, tokens):                 # (N, 196, 1024) -> pooled (N, 1024 * g * g), before the head
        x = tokens.float()
        for blk in self.blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = checkpoint(self._blk, blk, x, use_reentrant=False)
            else:
                x = self._blk(blk, x)
        x = self.norm(x)
        n, _, c = x.shape
        x = x.transpose(1, 2).reshape(n, c, *self.hw)
        return F.adaptive_avg_pool2d(x, self.g).flatten(1)       # (N, c * g * g), channel-major per cell

    def forward(self, tokens):                  # (N, 196, 1024) -> (N, D)
        return self.head(self.features(tokens))
