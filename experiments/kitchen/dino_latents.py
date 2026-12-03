"""Kitchen frames -> latents with the frozen DINOv2 ViT-S/14 our maze model uses (3 Dec 2026).

16 x 16 patch tokens -> averaged on an 8 x 8 grid (the knobs and the light switch are one or two patches) -> PCA to 1024,
fitted on training episodes only. One latent per env step of every demonstration.

Split (fixed): 20 % of the demonstrations are held out, half dev, half test. Maps and steering only see 'train'.

python experiments/kitchen/dino_latents.py         (needs data/kitchen/frames224 from render_dataset.py --size 224)
-> data/kitchen/dino224/{z.npy, meta.npz, pca.pt}, results/kitchen/goals/latent_content.json
"""
from __future__ import annotations

import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from system2.safe_runtime import apply_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "kitchen" / "dino224"
GRID, DIM = 8, 1024


def split(n_ep, lengths):
    """episode -> 'train' | 'dev' | 'test' | 'short' (recordings of a few steps)"""
    s = np.full(n_ep, "train", dtype=object)
    ok = np.flatnonzero(lengths >= 100); h = np.random.default_rng(0).permutation(ok)[: int(0.2 * len(ok))]
    s[h[: len(h) // 2]], s[h[len(h) // 2:]] = "dev", "test"
    s[lengths < 10] = "short"
    return s.astype(str)


class Encoder:
    """uint8 frames (N, 224, 224, 3) -> latents (N, 1024). Same function for the recorded and the live frames."""

    def __init__(self, device="cuda", pca=True):
        torch.hub._validate_not_a_forked_repo = lambda a, b, c: True
        self.dv = torch.device(device)
        self.net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(self.dv).eval().requires_grad_(False)
        self.m = torch.tensor([0.485, 0.456, 0.406], device=self.dv)[:, None, None]; self.s = torch.tensor([0.229, 0.224, 0.225], device=self.dv)[:, None, None]
        if pca:
            f = OUT / "pca.pt"; f = f if f.exists() else ROOT / "checkpoints" / "kitchen" / "pca_fp16.pt"       # committed copy, e.g. on a new machine
            p = torch.load(f, map_location=self.dv, weights_only=True); self.mu, self.V = p["mu"].float(), p["V"].float()

    @torch.no_grad()
    def grid(self, frames, batch=256):
        out = []
        for i in range(0, len(frames), batch):
            x = torch.as_tensor(np.ascontiguousarray(frames[i:i + batch]), device=self.dv).permute(0, 3, 1, 2).float() / 255
            with torch.autocast("cuda", torch.bfloat16):
                t = self.net.forward_features((x - self.m) / self.s)["x_norm_patchtokens"]
            g = t.float().transpose(1, 2).unflatten(2, (16, 16))
            out.append(torch.nn.functional.adaptive_avg_pool2d(g, GRID).flatten(1))
        return torch.cat(out)

    def __call__(self, frames):
        return (self.grid(frames) - self.mu) @ self.V


def decode(pool, jpgs):
    from PIL import Image
    return np.stack(list(pool.map(lambda b: np.asarray(Image.open(io.BytesIO(b))), jpgs)))


def main():
    apply_limits(); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    files = sorted((ROOT / "data" / "kitchen" / "frames224").glob("mixed-v2_w*.npz")); assert files
    heads = []                                                      # everything but the images, to lay out the rows
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            heads.append({k: d[k] for k in ("ep", "t", "obs", "act")})
    ep = np.concatenate([h["ep"] for h in heads]); t = np.concatenate([h["t"] for h in heads])
    row = np.empty(len(ep), int); row[np.lexsort((t, ep))] = np.arange(len(ep))        # shard row -> row sorted by (ep, t)
    order = np.argsort(row); ep, t = ep[order], t[order]
    obs, act = (np.concatenate([h[k] for h in heads])[order] for k in ("obs", "act"))
    L = np.bincount(ep) - 1; sp = split(len(L), L); tr = sp[ep] == "train"
    print(f"{len(ep)} frames, {len(L)} episodes: " + ", ".join(f"{(sp == k).sum()} {k}" for k in ("train", "dev", "test", "short")), flush=True)
    np.savez(OUT / "meta.npz", ep=ep, t=t, obs=obs, act=act, split=sp)
    E = Encoder(pca=False); pool = ThreadPoolExecutor(8)
    off = np.concatenate([[0], np.cumsum([len(h["ep"]) for h in heads])])
    Z = np.lib.format.open_memmap(OUT / "z.npy", mode="w+", dtype=np.float32, shape=(len(ep), DIM))
    rng = np.random.default_rng(0)
    G = []                                                          # PCA on ~12,000 training frames from all shards
    saved = ROOT / "checkpoints" / "kitchen" / "pca_fp16.pt"; refit = "--refit-pca" in sys.argv or not saved.exists()
    for i, f in enumerate(files if refit else []):
        with np.load(f, allow_pickle=True) as d:
            J = d["jpg"]; e = heads[i]["ep"]
        p = rng.choice(np.flatnonzero(sp[e] == "train"), 12000 // len(files), replace=False)
        G.append(E.grid(decode(pool, J[p])).cpu()); del J
    if refit:
        G = torch.cat(G); mu = G.mean(0); C = (G - mu).to(E.dv)
        torch.manual_seed(0); _, S, V = torch.svd_lowrank(C, q=DIM + 64, niter=4)
        var = (S[:DIM] ** 2).sum() / (C ** 2).sum()
        E.mu, E.V = mu.to(E.dv), V[:, :DIM].contiguous(); del C
    else:                                                           # the committed one: the committed steering networks only understand its latents
        p = torch.load(saved, map_location=E.dv, weights_only=True); E.mu, E.V, var = p["mu"].float(), p["V"].float(), 0.979
    torch.save(dict(mu=E.mu.cpu(), V=E.V.cpu()), OUT / "pca.pt")
    print(f"PCA {GRID}x{GRID}x384 -> {DIM}: {var:.3f} of the variance  {time.time() - t0:.0f}s", flush=True)
    for i, f in enumerate(files):
        with np.load(f, allow_pickle=True) as d:
            J = d["jpg"]
        for a in range(0, len(J), 1024):
            Z[row[off[i] + a: off[i] + min(len(J), a + 1024)]] = E(decode(pool, J[a:a + 1024])).cpu().numpy()
        del J; print(f"shard {i + 1}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    Z.flush()
    # content: ridge readout, fitted on training episodes, scored on dev episodes
    F = {"arm joints": range(0, 7), "gripper": [7, 8], "bottom burner": [20, 21], "top burner": [24, 25], "light switch": [26, 27], "slide cabinet": [28],
         "hinge cabinet": [29, 30], "microwave": [31], "kettle pos": [32, 33, 34], "kettle quat": [35, 36, 37, 38]}
    a, b = np.flatnonzero(tr)[::5], np.flatnonzero(sp[ep] == "dev")[::3]
    z = torch.as_tensor(Z[a], device=E.dv).double(); q = torch.as_tensor(Z[b], device=E.dv).double(); res = {}
    sd = z.std(); A = torch.cat([z / sd, torch.ones(len(z), 1, device=E.dv)], 1); B = torch.cat([q / sd, torch.ones(len(q), 1, device=E.dv)], 1)
    H = torch.linalg.solve(A.T @ A + 3.0 * torch.eye(A.shape[1], device=E.dv), A.T)
    for k, i in F.items():
        y, yt = (torch.as_tensor(obs[r][:, list(i)], device=E.dv).double() for r in (a, b))
        res[k] = round(float(1 - ((B @ (H @ y) - yt) ** 2).sum() / ((yt - yt.mean(0)) ** 2).sum()), 3)
    res["variance_kept"] = round(float(var), 3)
    o = ROOT / "results" / "kitchen" / "goals"; o.mkdir(parents=True, exist_ok=True)
    (o / "latent_content.json").write_text(json.dumps(res, indent=1)); print("CONTENT (R2 on dev episodes)", res, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
