"""The food game with the walking done by the MODEL: the trained predictor chooses every move. 14 Dec 2026.

Given: the list of empty cells, so the next place to go to is the next empty cell on the way. The moves are not given: CEM imagines
sequences of (forward, turn) with the predictor trained together with the where head, and keeps those whose imagined latents come
nearest to reference views of that place. No steering rule. One
safety rule: if its believed place stops changing while it drives forward, the next moves may only turn or back up (which ones is
still the planner's choice). 15 Dec: facing the cue and the last step to the feeding spot are planned the same way, toward reference
views of the wanted place AND heading, and end on the believed pose. The simulator's pose steers nothing; it is only logged.

python experiments/pointmaze_ego/food_game_plan.py --games 1 --trials 16 --block pyramid --out results/pointmaze_ego/food_game_plan
python experiments/pointmaze_ego/food_game_plan.py walktest
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

import experiments.pointmaze_ego.food_game as G


class Planner:
    def __init__(self, eyes, horizon=6, samples=384, iters=4, elites=40):
        self.e, self.H, self.N, self.I, self.K, self.mean, self.goals = eyes, horizon, samples, iters, elites, None, {}
        self.lo, self.hi = torch.tensor([-0.2, -0.8]).cuda(), torch.tensor([0.7, 0.8]).cuda()

    def goal(self, xy, yaw=None):
        """reference views of a place; with yaw, of that place looking that way (0.25 m counts as much as 0.2 rad)"""
        k = (round(float(xy[0]), 2), round(float(xy[1]), 2), None if yaw is None else round(float(yaw), 1))
        if k not in self.goals:
            d = np.linalg.norm(self.e.bxy - xy, axis=1)
            if yaw is not None:
                d = np.hypot(d / 0.25, G.wrap(self.e.byaw - k[2]) / 0.2)
            i = np.argsort(d)[:64 if yaw is None else 24]
            self.goals[k] = self.e.bank[torch.from_numpy(i).cuda()]
        return self.goals[k]

    @torch.no_grad()
    def __call__(self, zs, acts, goal, blocked=False):
        """zs: the last up to 3 latents; acts: the moves made between them -> the next (forward, turn)"""
        m = torch.zeros(self.H, 2).cuda() if self.mean is None else torch.cat([self.mean[1:], self.mean[-1:]])
        s = torch.tensor([0.35, 0.45]).cuda().repeat(self.H, 1)
        w = torch.arange(1, self.H + 1).cuda().float()
        z0 = torch.stack(zs)[None].expand(self.N, -1, -1)
        a0 = torch.tensor(np.array(acts).reshape(-1, 2), dtype=torch.float32).cuda().repeat(1, 5)[None].expand(self.N, -1, -1)
        hi = self.hi.repeat(self.H, 1)
        if blocked:                                              # not moving: the next 3 moves may only turn or back up
            hi[:3, 0] = -0.05
            m, s = torch.zeros_like(m), torch.tensor([0.35, 0.8]).cuda().repeat(self.H, 1)
        for _ in range(self.I):
            a = torch.minimum(torch.maximum(m + s * torch.randn(self.N, self.H, 2).cuda(), self.lo), hi)
            z, u, cost = z0, a0, 0
            for t in range(self.H):
                u = torch.cat([u, a[:, t].repeat(1, 5)[:, None]], 1)
                k = min(3, z.shape[1])
                with torch.autocast("cuda", torch.bfloat16):
                    n = self.e.head.pred(z[:, -k:], u[:, -k:])[:, -1].float()
                z = torch.cat([z, n[:, None]], 1)
                cost = cost + w[t] * torch.cdist(n, goal).topk(4, largest=False)[0].mean(1)
            b = a[cost.topk(self.K, largest=False)[1]]
            m, s = b.mean(0), b.std(0) + 0.03
        self.mean = m
        return m[0].cpu().numpy()


class PlanWalker(G.Walker):
    def new_trial(self, ctx):
        super().new_trial(ctx)
        self.plan = Planner(self.eyes) if not hasattr(self, "plan") else self.plan
        self.plan.mean, self.zs, self.acts, self.trace, self.free_in = None, [self.eyes.last_z], [], [], 0

    def step(self, a):
        im = super().step(a)
        self.zs, self.acts = (self.zs + [self.eyes.last_z])[-3:], (self.acts + [np.zeros(2) if callable(a) else np.asarray(a, float)])[-2:]
        return im

    def reach(self, xy, yaw, tol_xy, tol_yaw, n):
        """plan toward a pose until the BELIEVED pose is there"""
        ims, self.plan.mean, self.driver = [], None, "model"
        for _ in range(n):
            if np.linalg.norm(self.p - xy) < tol_xy and abs(G.wrap(yaw - self.h)) < tol_yaw:
                break
            ims.append(self.step(self.plan(self.zs, self.acts, self.plan.goal(xy, yaw))))
        self.plan.mean, self.driver = None, "still"
        return ims

    def turn_to(self, target, n=20):
        """face a point from where it believes it stands"""
        d = target - self.p
        return self.reach(self.p.copy(), float(np.arctan2(d[1], d[0])), 0.3, 0.15, n)

    def step_up(self, s):
        """stand 0.22 m in front of the feeding spot, facing it"""
        return self.reach(s - 0.22 * G.SIDE, float(np.arctan2(G.SIDE[1], G.SIDE[0])), 0.06, 0.3, 25)

    def move(self, tgt):
        way = self.path(self.cell_of(self.p), self.cell_of(tgt))     # over the empty cells it was given
        if len(way) > 1 and np.linalg.norm(self.p - self.centre(way[0])) > 0.45:
            g = self.centre(way[0])
        else:
            g = tgt if len(way) <= 2 else self.centre(way[1 if np.linalg.norm(self.p - self.centre(way[1])) > 0.6 else 2])
        self.trace = (self.trace + [self.p.copy()])[-5:]             # its own believed places
        if self.free_in == 0 and len(self.trace) == 5 and np.linalg.norm(self.trace[-1] - self.trace[0]) < 0.06 and np.mean([x[0] for x in self.acts]) > 0.1:
            self.free_in, self.trace = 4, []
        self.driver = "model"
        self.step(self.plan(self.zs, self.acts, self.plan.goal(g), blocked=self.free_in > 0))
        self.free_in = max(0, self.free_in - 1)


def walktest(n=12):
    eyes = G.Eyes()
    w = PlanWalker(eyes, 0, cue_b="pyramid")
    eyes.add_reference_views(w.env, 30000)
    rng, t0 = np.random.default_rng(0), time.time()
    for k in range(n):
        w.new_trial(int(rng.integers(2)))
        w.walk(0, int(rng.integers(1, 4)))
        x = w.walks[-1]
        print("WALK", x, f"{time.time() - t0:.0f} s", flush=True)
    print("WALK reached", sum(x["true"] is not None and G.PLACES[x["true"]] == x["to"] for x in w.walks), "of", n, "| place error median %.2f m" % np.median(w.err))


if __name__ == "__main__":
    if sys.argv[1:] == ["walktest"]:
        walktest()
    else:
        G.Walker = PlanWalker
        G.main()
