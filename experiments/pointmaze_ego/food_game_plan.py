"""The food game with the walking done by the MODEL: the trained predictor chooses every move. 14 Dec 2026.

Given: the list of empty cells, so the next place to go to is the next empty cell on the way. The moves are not given: CEM imagines
sequences of (forward, turn) with the predictor trained together with the where head, and keeps those whose imagined latents come
nearest to reference views of that place. No steering rule. One
safety rule: if its believed place stops changing while it drives forward, the next moves may only turn or back up (which ones is
still the planner's choice). 15 Dec: facing the cue and the last step to the feeding spot are planned the same way, toward reference
views of the wanted place AND heading, and end on the believed pose. The simulator's pose steers nothing; it is only logged.

python experiments/pointmaze_ego/food_game_plan.py --games 1 --trials 16 --block pyramid --out results/pointmaze_ego/food_game_plan
python experiments/pointmaze_ego/food_game_plan.py walktest --head <name>_lam1 --food-data <name> --no-celebrate
"""
import argparse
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
    assist = False                                               # --assist: once it has arrived, the game turns it to the object (it never moves it)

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

    def arrived(self, dst):
        """--show, as in a video game: true within 0.7 m of the cue or of the feeding spot of the arm it walks to, baited or not (simulator pose)"""
        return self.show_on and np.linalg.norm((self.env.centre(G.CELLS[1]) if dst == 1 else self.spots[dst]) - self.env.xy()) < 0.7

    def show(self, s, dist, n):
        """the agent stands still and the camera goes up to the place along its line of sight. The where head is not asked: the geometry
        latent and the believed place stay those of the agent, only the picture (so DINOv2) changes."""
        import mujoco
        e, ims, self.driver = self.env, [], "show"
        q, xy, yaw = e.data.qpos.copy(), e.xy(), e.yaw()
        v = (xy - s) / max(np.linalg.norm(xy - s), 1e-6)
        e.data.qpos[:], e.data.qvel[:] = [*(s + dist * v), np.arctan2(-v[1], -v[0])], 0
        mujoco.mj_forward(e.model, e.data)
        for _ in range(n):
            for _ in range(5):
                e.step(np.zeros(2))
            ims.append(e.render())
            if self.record:
                self.film.append((ims[-1], xy, self.p.copy(), self.note, self.ctx))
                self.rec.append(dict(geometry=self.eyes.last_z.cpu().numpy(), xy=xy, yaw=yaw, believed_xy=self.p.copy(), believed_yaw=self.h, action=np.zeros(2),
                                     trial=self.trial, ctx=self.ctx, eating=e.eat_t >= 0, driver=self.driver, note=self.note))
        e.data.qpos[:], e.data.qvel[:] = q, 0
        mujoco.mj_forward(e.model, e.data)
        self.driver = "still"
        return ims

    def look(self):
        if not self.show_on:
            return super().look()
        s = self.env.centre(G.CELLS[1])
        self.turn_to(s)
        return self.eyes.what(self.show(s, 0.5, 6)).mean(0).cpu().numpy()

    def turn_to(self, target, n=20):
        """face a point from where it believes it stands"""
        if self.assist:
            self.driver = "reflex"
            return super().turn_to(target)
        d = target - self.p
        return self.reach(self.p.copy(), float(np.arctan2(d[1], d[0])), 0.3, 0.15, n)

    def step_up(self, s):
        """face the feeding spot from the middle of the arm (next to the solid cheese there is no room to turn), then stand 0.22 m in front of it"""
        side = G.SIDES[min((2, 3), key=lambda k: np.linalg.norm(self.spots[k] - s))]
        if self.show_on:
            return self.turn_to(s) + self.show(s, 0.3, 12)
        if self.assist:                                          # the game turns it, the planner steps closer, the game turns it again
            ims = self.turn_to(s)
            ims += self.reach(s - 0.22 * side, float(np.arctan2(side[1], side[0])), 0.06, 0.3, 8)
            return ims + self.turn_to(s)
        yaw = float(np.arctan2(side[1], side[0]))
        return self.reach(s - 0.3 * side, yaw, 0.15, 0.25, 30) + self.reach(s - 0.22 * side, yaw, 0.06, 0.3, 15)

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
        im = self.step(self.plan(self.zs, self.acts, self.plan.goal(g), blocked=self.free_in > 0))
        self.free_in = max(0, self.free_in - 1)
        return im


def walktest(argv):
    """short walks from H, each arm walk with the last step to the food; gap = true distance to the feeding spot"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="theirs_dino_mix_lam1")
    ap.add_argument("--food-data", default="theirs_large_val")
    ap.add_argument("--no-celebrate", action="store_true")
    ap.add_argument("--flag", action="store_true")
    ap.add_argument("--layout", default="14dec", choices=tuple(G.LAYOUTS))
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args(argv)
    a.no_celebrate = a.no_celebrate or a.flag
    G.LAYOUTS[a.layout]()
    n, eyes = a.n, G.Eyes(a.head, a.food_data, not a.no_celebrate, a.flag)
    w = PlanWalker(eyes, 0, cue_b="pyramid", celebrate=not a.no_celebrate, flag=a.flag)
    eyes.add_reference_views(w.env, 30000)
    rng, t0, arms = np.random.default_rng(0), time.time(), []
    for k in range(n):
        w.new_trial(int(rng.integers(2)))
        w.walk(0, int(rng.integers(1, 4)))
        x = w.walks[-1]
        if w.last:
            arms.append(dict(w.last, baited=x["believed"] == 2 + w.ctx))
        print("WALK", x, w.last, f"{time.time() - t0:.0f} s", flush=True)
    print("WALK reached", sum(x["true"] is not None and G.PLACES[x["true"]] == x["to"] for x in w.walks), "of", n, "| place error median %.2f m" % np.median(w.err))
    if arms:
        print("LAST STEP", len(arms), "arm visits | gap median %.2f m, max %.2f m" % (np.median([x["gap"] for x in arms]), max(x["gap"] for x in arms)),
              "| ate", sum(x["truth_ate"] for x in arms), "of", sum(x["baited"] for x in arms), "baited | food sense right", sum(x["food"] == x["truth_ate"] for x in arms))


if __name__ == "__main__":
    if sys.argv[1:2] == ["walktest"]:
        walktest(sys.argv[2:])
    else:
        PlanWalker.show_on = "--show" in sys.argv
        PlanWalker.assist = PlanWalker.show_on or "--assist" in sys.argv
        G.Walker = PlanWalker
        G.main()
