"""The content-geometry paper's first-person PointMaze (arXiv 2611.35007), one regulariser at a time: no split, no KL. 14 Dec 2026.

  --method slow   Slow SVReg: pred + lam * SVReg_sliced(z) + (1/lam) * slowness(last 1/8 of z), gated residual predictor
                  (lam 10, encoder lr 1e-3: the paper's Medium column of Table 6)
  --method sig    SIGReg-BN: pred + lam * SIGReg(z), z = BatchNorm MLP projector on the encoder output, statistics per
                  frame (the form the paper uses for first-person mazes), plain predictor. The paper does not publish the
                  weight it selected (grid 0.05 to 192), nor the projector width (2048 here).
Both: plain ResNet (5 blocks, BatchNorm, flatten; Table 6) from scratch on 224 px, D = 128, causal transformer depth 6,
3-frame history, 20k steps x batch 32, Adam (encoder), AdamW 5e-4 (predictor), no stop-gradient. No DINO, no proprio.

Data as the paper: one smooth random drive through Medium, 20k frames (1 frame = 5 env steps), no objects; another drive for
validation. The world (walls, colours, camera) is our rebuild: the paper released none. Also runs on our Large data.

python experiments/pointmaze_ego/collect.py --maze medium --walls stripes --name paper_train --seed 0 --workers 1 --episodes 1 --steps 100000
python experiments/pointmaze_ego/collect.py --maze medium --walls stripes --name paper_val --seed 777 --workers 1 --episodes 1 --steps 40000
python experiments/pointmaze_ego/train_paper_alone.py --method slow --lams 10 --tag med_slow
python experiments/pointmaze_ego/train_paper_alone.py --final checkpoints/pointmaze_split/med_slow_lam10.pt
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np
import torch
import torch.nn as nn

import experiments.pointmaze_ego.train_split_paper as tp         # sets D = 128
import experiments.pointmaze_ego.train_split_lab as lab
from experiments.pointmaze_ego.train_split import spearman
from system2.slow_svreg import GatedResidualPredictor, participation_ratio, ridge_r2, sigreg, slowness, svreg

D, SKIP, H, T = 128, lab.SKIP, lab.H, lab.T


def set_dim(d):
    """latent size of the models built after this call (128 = the paper's mazes; 15 Dec: 384 for the where head)."""
    global D
    D = lab.D = int(d)


class Block(nn.Module):
    """plain (post-activation) residual block, stride 2."""

    def __init__(self, cin, cout):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                               nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, 2, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return torch.relu(self.f(x) + self.skip(x))


class ResNet5(nn.Module):
    """Table 6, mazes: ResNet (5 blocks), BatchNorm, flatten. Widths are not published (these are the repo's). 224 -> 7."""

    def __init__(self, widths=(32, 64, 128, 256, 256)):
        super().__init__()
        self.blocks = nn.Sequential(*[Block(a, b) for a, b in zip((3,) + widths, widths)])
        self.proj = nn.Linear(widths[-1] * 7 * 7, D)

    def forward(self, x):
        return self.proj(self.blocks(x * 2 - 1).flatten(1))


def lab_code(path, name):
    """a module of the temporal-straightening repo (same lab; third_party, pinned commit 2c3c766)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "third_party/temporal-straightening/models" / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class LabPredictor(nn.Module):
    """their ViTPredictor (depth 6, 16 heads of 64, MLP 2048, dropout 0.1) on [latent, 10-d action embedding], their action
    encoder (linear + LayerNorm on normalised actions); for Slow SVReg the paper's gate: z_t + c * f."""

    def __init__(self, gated, c0=0.1):
        super().__init__()
        self.act = lab_code("proprio.py", "lab_proprio").ProprioceptiveEmbedding(in_chans=SKIP * 2, emb_dim=10)
        self.vit = lab_code("vit.py", "lab_vit").ViTPredictor(num_patches=1, num_frames=H - 1, dim=D + 10, depth=6, heads=16,
                                                            mlp_dim=2048, pool="mean", dropout=0.1, emb_dropout=0)
        self.c = nn.Parameter(torch.full((D,), c0)) if gated else None
        self.register_buffer("a_mean", torch.zeros(SKIP * 2))
        self.register_buffer("a_std", torch.ones(SKIP * 2))

    def forward(self, z, a):
        f = self.vit(torch.cat([z, self.act((a - self.a_mean) / self.a_std)], -1))[..., :D]
        return f if self.c is None else z + self.c * f


class LabModel(nn.Module):
    """their SmallResNet (5 blocks, BatchNorm, flatten = the maze column of the paper's Table 6), random weights, D = 128."""

    def __init__(self, method, c0=0.1):
        super().__init__()
        self.method = method
        self.enc = lab_code("encoder/resnet.py", "lab_resnet").SmallResNet(dim=D)
        self.projector = nn.Sequential(nn.Linear(D, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, D)) if method == "sig" else nn.Identity()
        self.pred = LabPredictor(method == "slow", c0)

    def encode(self, px, _=None):
        lead = px.shape[:-3]
        x = px.reshape(-1, 224, 224, 3).permute(0, 3, 1, 2) / 127.5 - 1
        return self.projector(self.enc(x).squeeze(1)).reshape(*lead, D)


class Model(nn.Module):
    def __init__(self, method, c0=0.1):
        super().__init__()
        self.method = method
        self.enc = ResNet5()
        self.projector = nn.Sequential(nn.Linear(D, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, D)) if method == "sig" else nn.Identity()
        self.pred = GatedResidualPredictor(D, SKIP * 2, act_emb=10, depth=6, width=384, heads=6, hist=H - 1, c0=c0, gated=method == "slow")

    def encode(self, px, _=None):
        lead = px.shape[:-3]
        x = px.reshape(-1, 224, 224, 3).permute(0, 3, 1, 2) / 255
        return self.projector(self.enc(x)).reshape(*lead, D)


class Frames(tp.PixelSplit):
    """H5 shards cut into pieces of 80 states (a long drive becomes many pieces); frames read one by one."""

    def __init__(self, d):
        d = ROOT / d
        self.h = [h5py.File(s, "r") for s in sorted(d.glob("w*.h5"))]
        n = [int(h.attrs["n_frames"]) // (T * SKIP) for h in self.h]
        self.where = [(h, i * T * SKIP) for h, k in zip(self.h, n) for i in range(k)]
        get = lambda q: np.concatenate([h[q][:k * T * SKIP].reshape(k, T * SKIP, *h[q].shape[1:]) for h, k in zip(self.h, n)])
        self.n, pro = len(self.where), get("proprio")[:, ::SKIP]
        self.act = np.nan_to_num(get("action")).reshape(self.n, T, -1).astype(np.float32)
        self.xy, self.eating = get("xy")[:, ::SKIP], get("eating")[:, ::SKIP]
        self.yaw = np.arctan2(pro[..., 1], pro[..., 0])
        self.maze = json.loads(self.h[0].attrs["config"])["maze"]


class DinoWhere(nn.Module):
    """WHERE = this head, WHAT = DINOv2 itself (dino_what.py). The lab's GlobalProjector (random weights, D = 128) on frozen
    DINOv2 patch tokens, trained with Slow SVReg only (no SIGReg, no split, no KL) and the lab's gated predictor."""

    def __init__(self, method, c0=0.1):
        super().__init__()
        assert method == "slow"
        self.method = method
        self.enc = lab.lab_projector()
        self.pred = LabPredictor(True, c0)

    def encode(self, tok, _=None):
        lead = tok.shape[:-2]
        return self.enc(tok.reshape(-1, 196, 384).transpose(1, 2).reshape(-1, 384, 14, 14)).reshape(*lead, D)


class TokenTransformer(nn.Module):
    """14 x 14 DINOv2 patch tokens -> one latent: linear to 256, learned positions, a readout token, 4 pre-norm layers of 8 heads."""

    def __init__(self, width=256, depth=4, heads=8):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, width))
        self.pos = nn.Parameter(torch.randn(1, 197, width) * 0.02)
        self.read = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 4 * width, 0.0, "gelu", batch_first=True, norm_first=True),
                                         depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))

    def forward(self, tok):
        x = torch.cat([self.read.expand(len(tok), -1, -1), self.inp(tok)], 1) + self.pos
        return self.out(self.net(x)[:, 0])


class DinoTransformer(DinoWhere):
    """15 Dec: as DinoWhere, with a small transformer in place of the lab's convolutional projector."""

    def __init__(self, method, c0=0.1):
        super().__init__(method, c0)
        self.enc = TokenTransformer()

    def encode(self, tok, _=None):
        return self.enc(tok.reshape(-1, 196, 384)).reshape(*tok.shape[:-2], D)


class Tokens(lab.Split):
    """cached DINOv2 patch tokens (encode_patches.py)."""


KINDS = dict(lab=LabModel, ours=Model, dino=DinoWhere, dino_tf=DinoTransformer)


class Maze:
    def __init__(self, name):
        from envs.pointmaze_ego.world import MAZES, EgoMaze, parse
        env = EgoMaze.__new__(EgoMaze)
        env.wall = parse(MAZES[name])
        env.free = [tuple(c) for c in np.argwhere(~env.wall)]
        env._dist = env._all_pairs()
        self.env = env

    def cells(self, xy):
        return np.array([self.env._idx[self.env.cell_of(p)] for p in xy])

    def path(self, i, j):
        return self.env._dist[i, j]


def loss_fn(model, f, p, act, lam, beta, lam_sig):
    with torch.autocast("cuda", torch.bfloat16):
        z = model.encode(f)
        zh = model.pred(z[:, :-1], act)
    z, zh = z.float(), zh.float()
    pred = (zh - z[:, 1:]).pow(2).sum(-1).mean()
    if not isinstance(model, Model):                              # their loss is nn.MSELoss: the mean over the 128 dims
        pred = pred / D
    if model.method == "slow":
        reg, slow = svreg(z.reshape(-1, D), 256), slowness(z[..., -D // 8:])
        # the paper: lam = 10, slow weight 1/lam = 0.1. Other lam here rescale BOTH terms together (slow weight lam / 100),
        # to test the unknown scale of the prediction loss. (where_lam1 ran before this change, with slow weight 1.)
        return pred + lam * reg + lam / 100 * slow, dict(pred=pred, svreg=reg, slow=slow, gate_c=model.pred.c.abs().mean())
    reg = torch.stack([sigreg(z[:, t], 1024) for t in range(H)]).mean()
    return pred + lam * reg, dict(pred=pred, sigreg=reg)


def procrustes_r2(pc, xy):
    """the paper's map score: 1 = the top two PCs are a rotated, scaled copy of the positions."""
    a, b = pc - pc.mean(0), xy - xy.mean(0)
    s = np.linalg.svd(a.T @ b, compute_uv=False).sum()
    return float(s ** 2 / ((a ** 2).sum() * (b ** 2).sum()))


def top_pcs(v, k=3):
    x = v - v.mean(0)
    w, V = np.linalg.eigh(np.cov(x.T))
    return x @ V[:, ::-1][:, :k], w[::-1] / w.sum()


def measure(ztr, zv, tr, va, fit_eps):
    maze = Maze(va.maze)
    f, v = ztr.reshape(-1, D), zv.reshape(-1, D)
    p = np.random.default_rng(0).permutation(len(f))
    xf, xv, yaw, hf = tr.xy[fit_eps].reshape(-1, 2)[p], va.xy.reshape(-1, 2), va.yaw.reshape(-1), tr.yaw[fit_eps].reshape(-1)[p]
    cells, rng = maze.cells(xv), np.random.default_rng(1)
    i, j = rng.integers(0, len(v), 400000), rng.integers(0, len(v), 400000)
    d, path = np.linalg.norm(v[i] - v[j], axis=1), maze.path(cells[i], cells[j])
    near, same = path <= 1, np.abs((yaw[i] - yaw[j] + np.pi) % (2 * np.pi) - np.pi) < np.radians(20)
    xyd = np.linalg.norm(xv[i] - xv[j], axis=1)
    pc, share = top_pcs(v)
    return dict(xy_r2=float(np.mean(ridge_r2(f[p], xf, v, xv))), geodesic_rho=spearman(d, path),
                geodesic_rho_same_heading=spearman(d[same], path[same]), local_rho=spearman(d[near], xyd[near]),
                map_score=procrustes_r2(pc[:, :2], xv),
                heading_r2=float(np.mean(ridge_r2(f[p], np.c_[np.cos(hf), np.sin(hf)], v, np.c_[np.cos(yaw), np.sin(yaw)]))),
                PR=participation_ratio(v), var_share_pc1_pc2=float(share[:2].sum()))


@torch.no_grad()
def evaluate(model, tr, va, _maze, fit_eps):
    ztr, zv = lab.encode_eps(model, tr, fit_eps), lab.encode_eps(model, va, range(va.n))
    w = torch.arange(T - H + 1)[:, None] + torch.arange(H)
    z, act = zv[:, w].flatten(0, 1), torch.from_numpy(va.act).cuda()[:, w[:, :-1]].flatten(0, 1)
    model.eval()
    with torch.autocast("cuda", torch.bfloat16):
        zh = torch.cat([model.pred(z[i:i + 2048, :-1], act[i:i + 2048]) for i in range(0, len(z), 2048)]).float()
    model.train()
    var = z.reshape(-1, D).var(0).sum()
    return dict(measure(ztr.cpu().numpy(), zv.cpu().numpy(), tr, va, fit_eps),
                pred_rel=((zh - z[:, 1:]).pow(2).sum(-1).mean() / var).item(),
                copy_rel=((z[:, :-1] - z[:, 1:]).pow(2).sum(-1).mean() / var).item())


def make(a):
    set_dim(a.dim)
    m = KINDS[a.impl](a.method, a.c0).cuda()
    if a.impl != "ours":
        act = torch.from_numpy((Tokens if a.impl.startswith("dino") else Frames)(a.train).act).flatten(0, 1)
        m.pred.a_mean.copy_(act.mean(0))
        m.pred.a_std.copy_(act.std(0))
    enc = [q for k, q in m.named_parameters() if not k.startswith("pred.")]
    return m, lab.Opts([torch.optim.Adam(enc, lr=a.enc_lr), torch.optim.AdamW(m.pred.parameters(), lr=a.lr)])


def more_args(ap):
    ap.add_argument("--method", required=True, choices=("slow", "sig"))
    ap.add_argument("--impl", default="lab", choices=("lab", "ours", "dino", "dino_tf"), help="lab: their encoder, predictor and loss scale")
    ap.add_argument("--enc-lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=128, help="latent size D")
    ap.set_defaults(train="data/pointmaze_ego/paper_train", val="data/pointmaze_ego/paper_val", batch=32, steps=20000, pool=600,
                    swap=2, gate_step=0, eval_every=4000)


def final(ck):
    """all checks of one checkpoint, and the PCA map; on data with objects also food and cue, from the whole latent."""
    from experiments.pointmaze_ego.eval_split import auc, cue_looks, extra, logit
    st = torch.load(ROOT / ck, map_location="cuda", weights_only=False)
    a = st["args"]
    set_dim(a.get("dim", 128))
    m = KINDS[a.get("impl", "ours")](a["method"]).cuda()
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["model"].items()})
    cls = Tokens if a.get("impl", "ours").startswith("dino") else Frames
    tr, va, name = cls(a["train"]), cls(a["val"]), Path(ck).stem
    fit = np.arange(tr.n) if tr.n <= 2500 else np.arange(2500)
    ztr, zv = (lab.encode_eps(m, s, e).cpu().numpy() for s, e in ((tr, fit), (va, range(va.n))))
    sub = np.sort(np.random.default_rng(123).choice(tr.n, min(250, tr.n), replace=False))
    out = dict(ckpt=ck, method=a["method"], lam=st["lam_sv"], step=st["step"], maze=va.maze, train_states=tr.n * T, val_states=va.n * T,
               **measure(ztr[sub], zv, tr, va, sub))
    ev = va.eating.reshape(-1) > 0
    if ev.any():
        v, k = zv.reshape(-1, D), np.random.default_rng(0).permutation(tr.n * T)[:60000]
        ef = tr.eating[fit].reshape(-1)[k] > 0
        out["food_auc_linear"] = auc(logit(ztr.reshape(-1, D)[k], ef.astype(float), v), ev)
        frames = lambda n: [(e * T * SKIP, T * SKIP) for e in range(n)]
        (lt, ct), (lv, cv) = (cue_looks(extra(d), frames(s.n)) for d, s in ((a["train"], tr), (a["val"], va)))
        mean = lambda Z, looks: np.stack([Z.reshape(-1, D)[q[q % SKIP == 0] // SKIP].mean(0) for q in looks])
        s = logit(mean(ztr, lt), ct, mean(zv, lv))
        out["cue_linear_balanced_acc"] = float(np.mean([((s > 0) == (cv == 1))[cv == c].mean() for c in (0, 1)]))
        out["n_looks_train"], out["n_looks_val"] = len(lt), len(lv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xv = va.xy.reshape(-1, 2)
    pc, _ = top_pcs(zv.reshape(-1, D))
    xn = (xv - xv.min(0)) / np.ptp(xv, axis=0)
    rgb = np.c_[xn[:, 0], np.full(len(xn), 0.25), xn[:, 1]]
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.8))
    ax[0].scatter(xv[:, 1], xv[:, 0], c=rgb, s=4)
    ax[0].set_title("maze position (colour key)")
    ax[1].scatter(pc[:, 0], pc[:, 1], c=rgb, s=4)
    ax[1].set_title("latent PC1 / PC2, coloured by maze position")
    for q in (0, 1):
        c = ax[2 + q].scatter(xv[:, 1], xv[:, 0], c=pc[:, q], s=4, cmap="viridis")
        plt.colorbar(c, ax=ax[2 + q], fraction=0.04)
        ax[2 + q].set_title(f"maze coloured by PC{q + 1}")
    for q in (0, 2, 3):
        ax[q].set_aspect("equal")
        ax[q].invert_yaxis()
    fig.suptitle(f"{name}: xy R2 {out['xy_r2']:.3f}, geodesic rho {out['geodesic_rho']:.3f}, map score {out['map_score']:.2f}, PR {out['PR']:.1f}")
    fig.tight_layout()
    res = ROOT / "results/pointmaze_ego/split"
    fig.savefig(res / f"{name}_pca.png", dpi=110)
    (res / f"{name}_final.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "--final":
        for c in sys.argv[2:]:
            final(c)
    else:
        lab.make, lab.SUFFIX = make, "lam"
        if {"dino", "dino_tf"} & set(sys.argv):
            lab.Split = Tokens
        else:
            lab.Split, lab.TOK, lab.POOL_DTYPE = Frames, (224, 224, 3), torch.uint8
        lab.loss_fn, lab.evaluate, lab.Maze = loss_fn, evaluate, lambda: None
        lab.main(more_args)
