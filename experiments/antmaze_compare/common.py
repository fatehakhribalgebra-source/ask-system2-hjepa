"""Shared parts of the AntMaze comparison of 18 Dec 2026: data on the GPU, the released H-JEPA encoder, action units.

Data: data/ant_s5/{train,val}_px.npy + .npz (fetch_subset.py): whole episodes, one state every 5 env steps, as on Push-T.
Action of one model step = the 5 env actions after the state (5 x 8 = 40 numbers), normalised with the training subset.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent                                              # hjepa-src (H-JEPA 97054ec), ckpt/ and dl/ lie beside the repo
DATA, CK, RS, LOGS = ROOT / "data/ant_s5", ROOT / "checkpoints/antmaze_compare", ROOT / "results/antmaze_compare", ROOT / "logs/antmaze_compare"
for p in (ROOT, WORK / "hjepa-src", WORK / "hjepa-src/h_jepa"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
HJEPA_CKPT, HJEPA_NORM = WORK / "ckpt/Ant-hjepa-seed42/ant_hjepa_l3_object.ckpt", WORK / "ckpt/Ant/normalizer.pt"
SKIP, A = 5, 40


class Split:
    """pixels (E, T, 64, 64, 3) uint8 on the GPU; action (E, T, 40) normalised; qpos, qvel, xy (analysis and H-JEPA proprio)."""

    def __init__(self, split, pixels=True):
        z = np.load(DATA / f"{split}.npz")
        self.E, self.T, self.episodes = int(z["done"]), int(z["T"]), z["episodes"]
        st = action_stats()
        a = z["action"].reshape(self.E, self.T, SKIP, 8)
        self.action = torch.from_numpy(((a - st["mean"]) / st["std"]).reshape(self.E, self.T, A).astype(np.float32)).cuda()
        self.qpos, self.qvel, self.xy = z["qpos"], z["qvel"], z["xy"]
        if pixels:
            m = np.load(DATA / f"{split}_px.npy", mmap_mode="r")
            self.px = torch.empty((self.E, self.T, 64, 64, 3), dtype=torch.uint8, device="cuda")
            for i in range(0, self.E, 100):
                self.px[i:i + 100] = torch.from_numpy(np.array(m[i:min(i + 100, self.E)])).cuda()


_stats = None


def action_stats():
    """mean and std of the 8 raw env actions over the training subset."""
    global _stats
    if _stats is None:
        z = np.load(DATA / "train.npz")
        a = z["action"].reshape(-1, 8).astype(np.float64)
        _stats = dict(mean=a.mean(0).astype(np.float32), std=a.std(0).astype(np.float32))
    return _stats


class Windows:
    """random windows of h states inside one episode; the same seed gives the same windows to every model."""

    def __init__(self, E, T, h, batch, seed):
        self.E, self.n, self.h, self.batch = E, T - h + 1, h, batch
        self.g = torch.Generator("cuda").manual_seed(seed)
        self.r = torch.arange(h, device="cuda")

    def next(self):
        e = torch.randint(self.E, (self.batch, 1), device="cuda", generator=self.g)
        t = torch.randint(self.n, (self.batch, 1), device="cuda", generator=self.g)
        return e, t + self.r


class HJepa:
    """the released 3-level H-JEPA (seed 42), frozen: one image + joint angles and speeds -> its 3 level latents (384 each).
    Window 1 and stride 2 in time: the upper latents of a state are functions of that state alone."""

    def __init__(self):
        self.m = torch.load(HJEPA_CKPT, map_location="cpu", weights_only=False).cuda().eval().requires_grad_(False)
        self.m.interpolate_pos_encoding = True
        assert self.m.num_levels == 3 and all(int(j.temporal_window_size) == 1 for j in self.m.jepas)
        s = torch.load(HJEPA_NORM, map_location="cpu", weights_only=False)["stats"]["proprio"]
        self.pm, self.ps = (torch.as_tensor(np.asarray(s[k]), dtype=torch.float32).reshape(-1).cuda() for k in ("mean", "std"))
        self.im = torch.tensor([0.485, 0.456, 0.406]).cuda()
        self.isd = torch.tensor([0.229, 0.224, 0.225]).cuda()

    @torch.no_grad()
    def __call__(self, px, qpos, qvel):
        """uint8 (N, 64, 64, 3), (N, 15), (N, 14) -> (N, 3, 384)"""
        x = ((px.float() / 255 - self.im) / self.isd).permute(0, 3, 1, 2)
        p = (torch.cat([qpos[:, 2:], qvel], -1).float() - self.pm) / self.ps
        with torch.autocast("cuda", torch.bfloat16):
            z = [self.m.get_level(1).encoder.encode_info(dict(pixels=x[:, None], proprio=p[:, None]), key="pixels")["embed"]]
            for l in (2, 3):
                z.append(self.m.get_level(l).encoder.encode_info(dict(e=z[-1][:, None]), key="e")["embed"])
        return torch.stack([q.float().reshape(len(px), -1) for q in z], 1)


def clock():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log_command(note=""):
    """one line per run in logs/antmaze_compare/commands.log: start time and command"""
    LOGS.mkdir(parents=True, exist_ok=True)
    cmd = " ".join(["python", Path(sys.argv[0]).resolve().relative_to(ROOT).as_posix(), *sys.argv[1:]])
    with open(LOGS / "commands.log", "a", encoding="utf8") as f:
        f.write(f"{clock()}  {cmd}{('  # ' + note) if note else ''}\n")
    return cmd


def log_done(cmd, t0, note=""):
    with open(LOGS / "commands.log", "a", encoding="utf8") as f:
        f.write(f"{clock()}  END after {(time.time() - t0) / 60:.1f} min: {cmd}{('  # ' + note) if note else ''}\n")
