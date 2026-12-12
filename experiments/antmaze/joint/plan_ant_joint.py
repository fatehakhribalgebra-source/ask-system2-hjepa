# Copied from experiments/antmaze/joint/plan_ant_joint.py @ antmaze-resnet-2026-12-09 2356bdb (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Make the ant play: H-JEPA's own gradient-descent hierarchical planner on our joint Slow SVReg model (9 Dec 2026).

User decision (9 Dec): plan with H-JEPA's GD planner, not CEM, so our model and H-JEPA's released model are compared
with the same planner, settings and tasks; only the world model differs.

Everything planning-side is H-JEPA's code, unchanged (H-JEPA/h_jepa): planning_eval.run_planning_eval,
hierarchical_solver.HierarchicalSolver, stable_worldmodel GradientSolver, config/eval/ant_l3.yaml (AdamW GD, 90 steps,
100/100/400 samples, lr 0.06/0.1/0.1, level-1 horizon 4 x 5 env steps, receding horizon 2, budget 350 env steps),
the 50 fixed tasks assets/eval_trajs/ant/expert_grid_d3_n50.pt, and models/jepa.JEPA (encode / rollout / criterion).
Our trained modules are plugged into that JEPA class:
  level 1  encoder = [proprio MLP | ResNet] (pixels arrive ImageNet-normalised -> undone to [0, 1] as in training),
           action_embed = Linear(40 -> 10), predictor = our gated residual predictor
  level l  encoder = latent MLP, action_encoder = macro-action transformer (2 lower action embeddings -> 4),
           action_embed = Linear(4 -> 10), temporal stride 2, window 1
Normaliser = our training stats (proprio 27, action 8).

python experiments/antmaze/joint/plan_ant_joint.py --tag j_svreg_s0 [--num-eval 50] [--chunk 10]
-> results/antmaze/joint/plan_<tag>/metrics.yaml (success rate) + chunks/
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HJ = ROOT / "H-JEPA" / "h_jepa"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HJ)); sys.path.insert(0, str(ROOT / "experiments" / "antmaze" / "joint"))
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from models.jepa import JEPA                                   # H-JEPA
from train_ant_joint import LEVELS, OUT, STRIDE, Joint, stats  # ours

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class L1Encoder(nn.Module):
    """H-JEPA encoder API: encode_info(info, key) -> {'embed': (B*T, D)}."""

    def __init__(self, l1):
        super().__init__()
        self.l1 = l1

    def encode_info(self, info, *, key, allow_cls_token=True):
        px = info[key].float()                                       # (B, T, 3, 64, 64), ImageNet-normalised
        B, T = px.shape[:2]
        x = px.flatten(0, 1)
        x = x * IMNET_STD.to(x) + IMNET_MEAN.to(x)                   # back to [0, 1], as in training
        pr = info["proprio"].float().flatten(0, 1)
        return {"embed": torch.cat([self.l1.prop(pr), self.l1.pix(x)], -1)}


class UpEncoder(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp

    def encode_info(self, info, *, key, allow_cls_token=True):
        z = info[key].float()                                        # (B, T, D) or (B, T, 1, D) after windowing
        return {"embed": self.mlp(z.reshape(-1, z.shape[-1]))}


class Pred(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, emb, act_emb):
        return self.p(emb, act_emb)


class Macro(nn.Module):
    """Pads (zeros past the end of the plan) are fed as zeros, like the zero-padded chunks H-JEPA uses."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, mask=None):
        return self.m(x)


class OurHJEPA(nn.Module):
    """The interface planning_eval / HierarchicalSolver need: num_levels, get_level(l), normalizer_artifact."""

    def __init__(self, joint):
        super().__init__()
        lv = [JEPA(L1Encoder(joint.l1), Pred(joint.l1.pred), joint.l1.act, None, level=1)]
        for i, u in enumerate(joint.ups, 2):
            lv.append(JEPA(UpEncoder(u.enc), Pred(u.pred), u.act, Macro(u.macro), level=i,
                           temporal_stride=STRIDE, temporal_window_size=1))
        self.lv = nn.ModuleList(lv)
        st = stats()
        dummy = lambda n: dict(mean=np.zeros(n), std=np.ones(n), count=0)
        self.normalizer_artifact = {"format": "lejepa_training_normalizer_v1", "stats": {
            "action": dict(mean=st["am"], std=st["as_"], count=0),
            "proprio": dict(mean=st["pm"], std=st["ps"], count=0),
            "xy": dummy(2), "qpos": dummy(15), "qvel": dummy(14)}}   # not model inputs

    @torch.no_grad()
    def fill_action_queues(self, joint, n=4000, seed=0):
        """H-JEPA's upper-level GD starts from the mean / std of a queue of the last 4000 macro-actions seen in
        training (queue_size 4000, ant_hjepa_l3.yaml). We did not keep one, so we fill it after training: macro-actions
        of the final model on random training clips, the first one of each clip (H-JEPA queues latent_actions[:, 0])."""
        from train_ant_joint import TRAIN_H5, Clips
        it = iter(Clips(str(TRAIN_H5), 16, 2, seed))
        dv = next(self.parameters()).device
        qs = [[] for _ in joint.ups]
        while len(qs[0]) * 32 < n:
            px, pr, ac = (t.to(dv) for t in next(it))
            z, a = joint.l1.encode(px, pr), joint.l1.act(ac)
            for i, u in enumerate(joint.ups):
                m = (z[:, ::STRIDE].shape[1])
                idx = torch.arange(m - 1, device=dv)[:, None] * STRIDE + torch.arange(STRIDE, device=dv)
                lat = u.macro(a[:, idx])                    # (B, m-1, 4), before the action embedding
                qs[i].append(lat[:, 0])
                z, a = u.enc(z[:, ::STRIDE]), u.act(lat)
        for lvl, q in zip(self.lv[1:], qs):
            del lvl.latent_action_queue                   # a plain None attribute when built with queue size 0
            lvl.configure_action_queue(n)
            lvl._buffers["latent_action_queue"] = torch.cat(q)[:n]

    @property
    def num_levels(self):
        return len(self.lv)

    def get_level(self, level):
        return self.lv[level - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--num-eval", type=int, default=50)
    ap.add_argument("--chunk", type=int, default=10, help="tasks per World (resumable per chunk)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default="ant_l3")
    a = ap.parse_args()

    ck = torch.load(OUT / "runs" / a.tag / "ckpt.pt", map_location="cpu", weights_only=False)
    args = ck["args"]
    joint = Joint(args["mode"], args["D"], args["P"], args["encoder"], args["lam"], args["beta"])
    joint.load_state_dict(ck["model"])
    model = OurHJEPA(joint).cuda().eval()
    model.fill_action_queues(joint)
    print(f"[{a.tag}] step {ck['step']}, {LEVELS} levels", flush=True)

    import planning_eval as pe                                   # H-JEPA, unchanged
    cfg = pe.load_eval_config(a.config)
    cfg.cache_dir = str(ROOT / "data" / "datasets")
    cfg.seed = a.seed
    cfg.eval.num_eval = a.num_eval
    cfg.eval.chunk_size = a.chunk
    cfg.load_eval_trajs_path = str(HJ / "assets" / "eval_trajs" / "ant" / "expert_grid_d3_n50.pt")
    out = ROOT / "results" / "antmaze" / "joint" / f"plan_{a.tag}_{a.config}_s{a.seed}"
    m = pe.run_planning_eval(cfg, model=model, results_dir=out)
    print(f"SUCCESS {m['success_rate']:.1f}% over {a.num_eval} tasks -> {out}", flush=True)


if __name__ == "__main__":
    main()
