"""Planning on visual AntMaze with the two predictors: same planner, same tasks, same noise, goal scored on geometry. 18 Dec 2026.

Env and tasks: H-JEPA's, unchanged (swm/OGBAntMaze-v0, medium, 64 px, start and goal 3 cells apart, 350 env steps, solved when
the ant is within 1.0 of the goal; world.evaluate_from_dataset with the settings of config/eval/ant_l3.yaml).
  --tasks official   the 50 fixed tasks expert_grid_d3_n50.pt
  --tasks extra      100 more from the same rule (start: any free cell; goal: any cell 3 cells away on the shortest path; the same
                     position noise), drawn with seed 1001
  --tasks dev        20 tasks from the same rule, seed 2002: only for checking the code and the planner settings
Planner: the CEM of experiments/pusht/plan.py (200 samples, 30 elites, 30 iterations, horizon 5 model steps = 25 env steps; the
first model step is executed, then it plans again; last-state cost for the first 4 plans, then weights 2^t). Actions stay in the
env's range [-1, 1]. Cost: distance of predicted and goal geometry token. H-JEPA's tokens are never part of the cost.
The noise is drawn for every task from the task's own seed, so both models search with the same random numbers.
One World per process (Windows: a second World renders black frames).

python experiments/antmaze_compare/plan.py --model hjepa_geometry_s0 --tasks official
-> results/antmaze_compare/plan_<model>_<tasks>.json
"""
import argparse
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
import numpy as np
import torch

from common import A, CK, RS, SKIP, WORK, HJepa, action_stats, log_command, log_done
from train_geometry import load_geometry
from world_model import load_world

import stable_worldmodel as swm
from omegaconf import OmegaConf
from planning_eval import load_eval_config
from stable_worldmodel.policy import BasePolicy

HORIZON, BUDGET = 5, 350
OFFICIAL = WORK / "dl/expert_grid_d3_n50.pt"


def grid_tasks(n, seed, dist=3):
    """start and goal positions by the rule of H-JEPA's generate_maze_expert_grid_eval_tasks.py (--goal-cell-set all)"""
    from scripts.generate_maze_expert_grid_eval_tasks import _bfs_distances, _build_locomaze_env, _sample_xy_from_cell
    env = _build_locomaze_env(load_eval_config("ant_l3"))
    cells, rng = [tuple(c) for c in env.all_cells], np.random.default_rng(seed)
    near = {c: sorted(g for g, d in _bfs_distances(c, set(cells)).items() if d == dist) for c in cells}
    near = {c: g for c, g in near.items() if g}
    starts, out = sorted(near), []
    for _ in range(n):
        s = starts[rng.integers(len(starts))]
        g = near[s][rng.integers(len(near[s]))]
        out.append((_sample_xy_from_cell(env, s, rng), _sample_xy_from_cell(env, g, rng)))
    env.close()
    return out


def payload(name):
    """H-JEPA's task file, or the same format with other start and goal positions (the runner settles the ant at both itself)"""
    p = torch.load(OFFICIAL, map_location="cpu", weights_only=False)
    if name == "official":
        return p
    data = []
    for i, (s, g) in enumerate(grid_tasks(*dict(extra=(100, 1001), dev=(20, 2002))[name])):
        ep = {k: (v[[0, -1]].clone() if torch.is_tensor(v) and v.ndim and len(v) > 1 else v) for k, v in p["data"][0].items() if not k.startswith("_")}
        ep["xy"] = torch.as_tensor(np.stack([s, g])).to(ep["xy"].dtype)
        data.append(ep)
    return dict(p, data=data, episodes_idx=list(range(len(data))))


class CEM(BasePolicy):
    """plans every SKIP env steps for the tasks that are not solved yet"""

    def __init__(self, model, a, seeds):
        super().__init__()
        self.m, st = load_world(CK / f"{model}.pt")
        self.geo, self.hj = load_geometry(CK / f"{st['geometry']}.pt"), HJepa() if self.m.levels else None
        self.a, self.E, self.world = a, len(seeds), None
        self.gens = [torch.Generator("cuda").manual_seed(int(s)) for s in seeds]
        s = action_stats()
        self.mean, self.std = torch.from_numpy(s["mean"]).cuda(), torch.from_numpy(s["std"]).cuda()
        self.lo, self.hi = (((v - self.mean) / self.std).repeat(SKIP) for v in (-1.0, 1.0))
        self.chunk = 120_000 // self.m.n
        self.reset()

    def reset(self):
        self.t, self.plan_no, self.todo = 0, 0, []
        self.mu = torch.zeros(self.E, HORIZON, A, device="cuda")
        self.done, self.goal, self.track = np.zeros(self.E, bool), None, []
        self.start = self.goal_xy = None

    def encode(self, px, qpos=None, qvel=None):
        with torch.autocast("cuda", torch.bfloat16):
            g = self.geo.encode(px).float()
        h = self.hj(px, qpos, qvel) if self.hj and qpos is not None else torch.zeros(len(px), self.m.levels, 384, device="cuda")
        return self.m.units(h, g)

    @torch.no_grad()
    def get_action(self, info, **kw):
        to = lambda k: torch.from_numpy(np.array(info[k][:, -1])).cuda()
        if self.world.terminateds is not None:
            self.done |= np.asarray(self.world.terminateds, bool)
        if self.goal is None:
            self.goal = self.encode(to("goal"))[1]
            self.start, self.goal_xy = np.array(info["xy"][:, -1]), np.array(info["goal_xy"][:, -1])
            self.images = [int(np.array(info[k][:, -1]).astype(np.int64).sum()) for k in ("pixels", "goal")]
        if not self.todo:
            self.track.append(np.round(np.array(info["xy"][:, -1], float), 2).tolist())
            self.todo = list(self.plan(to("pixels"), to("qpos"), to("qvel")))
        self.t += 1
        return self.todo.pop(0)

    def plan(self, px, qpos, qvel):
        a, K = self.a, HORIZON
        live = np.where(~self.done)[0]
        noise = torch.stack([torch.randn(a.iters, a.samples, K, A, device="cuda", generator=g) for g in self.gens])     # always for all tasks
        act = torch.zeros(self.E, SKIP, 8, device="cuda")
        if len(live):
            i = torch.from_numpy(live).cuda()
            h, g = self.encode(px[i], qpos[i], qvel[i])
            mu, sig, wt = self.mu[i], torch.ones(len(i), K, A, device="cuda"), 2.0 ** torch.arange(K, device="cuda")
            wt = wt / wt.sum() if self.plan_no >= K - 1 else torch.eye(K, device="cuda")[-1]
            hr, gr, goal = (q.repeat_interleave(a.samples, 0) for q in (h, g, self.goal[i]))
            for it in range(a.iters):
                x = mu[:, None] + sig[:, None] * noise[i, it]
                x[:, 0] = mu
                x = torch.maximum(torch.minimum(x, self.hi), self.lo)
                f, cost = x.flatten(0, 1), []
                for c in range(0, len(f), self.chunk):
                    s = slice(c, c + self.chunk)
                    with torch.autocast("cuda", torch.bfloat16):
                        p = self.m.rollout(hr[s], gr[s], f[s])
                    cost.append((p.float() - goal[s][:, None]).pow(2).mean(-1) @ wt)
                top = torch.cat(cost).reshape(len(i), -1).topk(a.elites, largest=False).indices
                el = x.gather(1, top[..., None, None].expand(-1, -1, K, A))
                mu, sig = el.mean(1), el.std(1)
            self.mu[i] = torch.cat([mu[:, 1:], torch.zeros_like(mu[:, :1])], 1)
            act[i] = mu[:, 0].reshape(-1, SKIP, 8)
        self.plan_no += 1
        act = (act * self.std + self.mean).clamp(-1, 1)
        return act.transpose(0, 1).cpu().numpy().astype(np.float32).reshape(SKIP, *self.env.action_space.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True, choices=("official", "extra", "dev"))
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--elites", type=int, default=30)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    out = RS / f"{a.name or f'plan_{a.model}_{a.tasks}'}.json"
    if out.exists():
        raise SystemExit(f"{out.name} exists: nothing to do")
    cmd, t0 = log_command(), time.time()
    torch.cuda.set_per_process_memory_fraction(0.8)
    p = payload(a.tasks)
    n, base = len(p["data"]), dict(official=0, extra=1000, dev=9000)[a.tasks]
    seeds = [a.seed * 100_000 + base + i for i in range(n)]
    cfg = load_eval_config("ant_l3")
    cfg.world.num_envs = n
    cfg.world.max_episode_steps = 2 * BUDGET
    assert int(cfg.eval.eval_budget) == BUDGET and cfg.eval.start_state_mode == cfg.eval.goal_state_mode == "xy_neutral"
    world = swm.World(**OmegaConf.to_container(cfg.world, resolve=True), image_shape=(64, 64), verbose=0)
    for i, e in enumerate(world.envs.unwrapped.envs):           # the ant settles at start and goal with a few random actions: fix them
        e.unwrapped.action_space.seed(seeds[i])
    policy = CEM(a.model, a, seeds)
    policy.world = world
    world.set_policy(policy)
    t1 = time.time()
    r = world.evaluate_from_dataset(None, episodes_idx=None, start_steps=None, goal_offset_steps=int(cfg.eval.goal_offset_steps), eval_budget=BUDGET,
                                    callables=OmegaConf.to_container(cfg.eval.callables, resolve=True), load_eval_trajs_path=p,
                                    start_state_mode="xy_neutral", goal_state_mode="xy_neutral")
    sec, track = time.time() - t1, np.array(policy.track)       # (plans, tasks, 2)
    d = np.linalg.norm(track - policy.goal_xy[None], axis=-1)
    rows = [dict(task=f"{a.tasks}_{i:03d}", solved=bool(r["episode_successes"][i]), env_steps=int(r["steps_to_success"][i]) if np.isfinite(r["steps_to_success"][i]) else None,
                 start=np.round(policy.start[i], 3).tolist(), goal=np.round(policy.goal_xy[i], 3).tolist(), closest=round(float(d[:, i].min()), 2),
                 path=track[:, i].tolist()) for i in range(n)]
    out.write_text(json.dumps(dict(args=vars(a), command=cmd, date=time.strftime("%Y-%m-%d %H:%M"), step_budget=BUDGET, horizon_model_steps=HORIZON, env_steps_per_model_step=SKIP,
                                   solved=sum(q["solved"] for q in rows), of=n, minutes=round(sec / 60, 2), image_sums=policy.images, tasks=rows)))
    print(f"{out.stem}: {sum(q['solved'] for q in rows)}/{n} solved, {sec / 60:.1f} min; start distance {d[0].mean():.1f}, closest {d.min(0).mean():.1f}", flush=True)
    log_done(cmd, t0, f"{sum(q['solved'] for q in rows)}/{n} solved")


if __name__ == "__main__":
    main()
