"""A real walk: the mouse plans its own actions with the level-1 world model (9 Dec 2026).

No path-follower. System 2's route (e.g. H -> J -> A) is turned into goal VIEWS: for each cell on the route the frame
the mouse would see standing there facing along the route, plus at each corner the view facing the new way
(rendered once, like remembered pictures). The mouse
then plans in the level-1 latent with CEM: sample action sequences (horizon 8 model steps = 40 env steps), roll them
out with the gated residual predictor, keep the ones whose predicted latents end closest to the goal view, execute the
first model step (5 env steps), re-encode the real frame, replan (MPC). It moves to the next goal view when its
current latent is within tau of the goal latent (tau = 0.3 x the median distance between consecutive views).
The true position is used only to score the walk.

python experiments/mouse/plan_walk.py --routes H-A H-B --out results/mouse/plan_walk
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import imageio.v2 as iio
import numpy as np
import torch

from envs.mouse.world import MouseWorld
from experiments.mouse.encode_dino import features, load_dino
from experiments.mouse.train_mouse_l1 import MouseL1

SKIP = 5
CRUISE = 0.8              # forward speed / MAX_V written into the proprio of goal views on the way
TAU = 0.3                 # switch goal view when within 0.3 x the typical distance between consecutive views


class Planner:
    def __init__(self, ckpt, dv="cuda", H=8, N=300, iters=4, elite=30, seed=0):
        self.dv, self.H, self.N, self.iters, self.elite = dv, H, N, iters, elite
        self.dino = load_dino(dv)
        self.m = MouseL1().to(dv).eval()
        self.m.load_state_dict(torch.load(ROOT / ckpt, map_location=dv)["model"])
        self.g = torch.Generator(device=dv).manual_seed(seed)

    @torch.no_grad()
    def encode(self, frame, prop):
        f = features(self.dino, np.ascontiguousarray(frame[None]), self.dv)
        return self.m.encode(f, torch.as_tensor(prop[None], device=self.dv, dtype=torch.float32)).float()[0]

    @torch.no_grad()
    def rollout(self, zh, ah, plan):
        """zh (k, D) real history (k <= 3), ah (k-1, 10) real actions between them, plan (N, H, 2) -> (N, H, D)."""
        N = plan.shape[0]
        Z = zh[None].expand(N, -1, -1)
        A = ah[None].expand(N, -1, -1) if len(ah) else zh.new_zeros(N, 0, 10)
        out = []
        for t in range(self.H):
            a = plan[:, t].repeat(1, SKIP)                       # one (forward, turn) held for the 5 env steps
            A_ = torch.cat([A, a[:, None]], 1)[:, -3:]
            Z_ = Z[:, -3:]
            z_next = self.m.pred(Z_, A_[:, -Z_.shape[1]:])[:, -1]
            out.append(z_next)
            Z, A = torch.cat([Z, z_next[:, None]], 1), A_
        return torch.stack(out, 1)

    @torch.no_grad()
    def plan(self, zh, ah, zg, mu=None):
        mu = torch.zeros(self.H, 2, device=self.dv) if mu is None else mu
        sd = torch.full((self.H, 2), 0.6, device=self.dv)
        w = torch.linspace(0.3, 1.0, self.H, device=self.dv)
        for _ in range(self.iters):
            p = (mu + sd * torch.randn(self.N, self.H, 2, device=self.dv, generator=self.g)).clamp(-1, 1)
            p[0] = mu.clamp(-1, 1)
            Zr = self.rollout(zh, ah, p)
            cost = ((Zr - zg).norm(dim=-1) * w).sum(1)
            el = p[cost.topk(self.elite, largest=False).indices]
            mu, sd = el.mean(0), el.std(0).clamp_min(0.05)
        return mu


def goal_views(env, P, route):
    """Route of place names -> list of (cell, frame, proprio) along the BFS path, facing along the route."""
    lay = env.lay
    cells = [lay.places[r] for r in route]
    path = [cells[0]]
    for a, b in zip(cells[:-1], cells[1:]):
        path += lay.path(a, b)[1:]
    views = []

    def view(c, d):
        env.reset(seed=0, start=c, yaw=float(np.arctan2(d[1], d[0])), food=[])
        for _ in range(3):
            env.step([0.0, 0.0])
        views.append((c, env.render("ego"), env.proprio()))
    for i, (prev, c) in enumerate(zip(path[:-1], path[1:])):
        d = np.array(lay.centre(*c)) - np.array(lay.centre(*prev))
        view(c, d)
        if i + 2 < len(path):                              # a corner: second view, same spot, facing the new way
            d2 = np.array(lay.centre(*path[i + 2])) - np.array(lay.centre(*c))
            if abs(d @ d2) < 1e-6:
                view(c, d2)
    return path, views


def walk(env, P, route, cap=160, food_at=None, video=None):
    lay = env.lay
    path, views = goal_views(env, P, route)
    def goal_prop(p, last):                          # on the way: a mouse that walks on (cruise speed); at the end: at rest
        p = p.copy()
        if not last:
            p[2] = CRUISE
        return p
    zgs = [P.encode(f, goal_prop(p, i == len(views) - 1)) for i, (_, f, p) in enumerate(views)]
    start = lay.places[route[0]]
    d0 = np.array(lay.centre(*path[1])) - np.array(lay.centre(*start))
    env.reset(seed=1, start=start, yaw=float(np.arctan2(d0[1], d0[0])), food=food_at or [])
    z0 = P.encode(env.render("ego"), env.proprio())
    chain = [z0] + zgs
    tau = TAU * float(np.median([(a - b).norm().item() for a, b in zip(chain[:-1], chain[1:])]))
    zs, acts, gi, mu, log, frames = [], [], 0, None, [], []
    t0 = time.time()
    for k in range(cap):
        fr = env.render("ego")
        z = P.encode(fr, env.proprio())
        zs.append(z); zs = zs[-3:]
        dist = (z - zgs[gi]).norm().item()
        while gi < len(zgs) - 1 and (dist < tau or (z - zgs[gi + 1]).norm().item() < dist):
            gi += 1; mu = None                          # there, or already closer to the next view: move on
            dist = (z - zgs[gi]).norm().item()
        true_cell = lay.cell_of(env.mouse_xy())
        log.append(dict(k=k, goal=gi, latent_dist=round(dist, 3), cell=list(map(int, true_cell)),
                        xy=env.mouse_xy().round(3).tolist()))
        if gi == len(zgs) - 1 and dist < tau:
            break
        ah = torch.stack(acts[-(len(zs) - 1):]) if len(zs) > 1 else torch.zeros(0, 10, device=P.dv)
        mu = P.plan(torch.stack(zs), ah, zgs[gi], None if mu is None else torch.cat([mu[1:], mu[-1:]]))
        a = mu[0].clamp(-1, 1).cpu().numpy()
        for _ in range(SKIP):
            env.step(a)
        acts.append(torch.as_tensor(np.tile(a, SKIP), device=P.dv, dtype=torch.float32)); acts = acts[-2:]
        if video is not None:
            top = env.render("top")
            frames.append(np.concatenate([fr, views[gi][1], top], 1))
    end = lay.cell_of(env.mouse_xy())
    goal = tuple(lay.places[route[-1]])
    res = dict(route="-".join(route), reached=tuple(end) == goal, model_steps=k + 1, env_steps=(k + 1) * SKIP,
               end_cell=list(map(int, end)), goal_cell=list(goal), goals_passed=gi, n_goals=len(zgs),
               tau=round(tau, 3), sec=round(time.time() - t0, 1), log=log)
    if video is not None and frames:
        iio.mimsave(video, frames, fps=10, macro_block_size=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/mouse_l1/l1_a_top64.pt")
    ap.add_argument("--routes", nargs="+", default=["H-A", "H-B", "H-C"])
    ap.add_argument("--cap", type=int, default=160, help="model steps (x5 env steps)")
    ap.add_argument("--out", default="results/mouse/plan_walk")
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    env = MouseWorld("tmaze", seed=0, n_food=1)
    P = Planner(a.ckpt)
    allr = []
    for r in a.routes:
        res = walk(env, P, r.split("-"), cap=a.cap, video=str(out / f"walk_{r}.mp4"))
        print(f"{res['route']}: reached {res['reached']} in {res['model_steps']} model steps "
              f"({res['env_steps']} env steps), goals {res['goals_passed'] + 1}/{res['n_goals']}, end {res['end_cell']}, "
              f"{res['sec']} s", flush=True)
        allr.append(res)
    json.dump(dict(args=vars(a), walks=allr), open(out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
