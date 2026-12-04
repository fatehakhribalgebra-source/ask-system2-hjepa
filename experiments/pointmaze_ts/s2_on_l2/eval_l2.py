"""Adaptive System 2 ON LEVEL 2 of the many-maze H-JEPA, with real vision and steering (as the RGM on level 3 in AntMaze).

  see    image -> level 1 latent (many-maze JEPA) -> level 2 latent -> place of S2's map (l2_map.py)
  plan   S2 plans a route over the places; the trust rule (system2/level2.py) says how far each connection is believed
  act    the level-2 latent of the next place is level 1's subgoal, to be matched after K = 4 model steps
  goal   in a goal place, or without a route, level 2's own gradient planner (SlowPlanner) takes over

Tasks, budget and success test are those of experiments/pointmaze_ts/eval_s2.py (same seeds, so same starts and goals).
--belief fixed: the map is always believed; learned: trust rule with the saved weights (fitted in other mazes, on another map)
--memory ind: every task starts with no experience; life: groups of 10 tasks, each group starts with what the earlier ones lived through
"""
import argparse
import json
import time
from pathlib import Path

from l2_map import HERE, K, fit_map, level1, map_states, slow_of, world

import numpy as np
from scipy.sparse.csgraph import dijkstra

from system2.level2 import NAMES, Level2


class S2(Level2):
    """Level2 with its clock on level 2 (one attempt lasts K times longer in model steps) and the route kept for the video"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.patience = self.patience * K; self.pre = None

    def step(self, s):
        if self.src is not None:
            self.age += 1
            if s != self.src:
                self._record(self.D[s] < self.D[self.src])
            elif self.age > self.patience[s]:
                self._record(False)
        if s in self.goals:
            self.src = None; return None
        if self.src is None:
            self.X = self.features(); C = self.base / self.p_open(self.X)
            self.D, self.pre, _ = dijkstra(np.where(np.isfinite(C), C, 0).T, indices=sorted(self.goals), min_only=True, return_predecessors=True)
            if not np.isfinite(self.D[s]):
                return None
            self.src, self.tgt, self.age = s, int(self.pre[s]), 0
        return self.tgt

    def route(self, s, cap=48):
        r = [s]
        while r[-1] not in self.goals and self.pre[r[-1]] >= 0 and len(r) < cap:
            r.append(int(self.pre[r[-1]]))
        return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maze", default="original"); ap.add_argument("--belief", default="learned", choices=["fixed", "learned"])
    ap.add_argument("--memory", default="ind", choices=["ind", "life"]); ap.add_argument("--seen", default="original", help="images the places are known by: original | <maze>")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--n-evals", type=int, default=50); ap.add_argument("--budget", type=int, default=60); ap.add_argument("--tag", default=""); ap.add_argument("--ladder", default="pg_BAC", help="pg_BAC: 32 places | pg_BA: 256 places")
    a = ap.parse_args(); n = a.n_evals; G = 10 if a.memory == "life" else n
    lad = "" if a.ladder == "pg_BAC" else "_" + a.ladder; name = f"l2{lad}_{a.belief}_{a.memory}_seen{'own' if a.seen == a.maze and a.maze != 'original' else 'old'}_{a.maze}_s{a.seed}_n{n}{a.tag}"
    (HERE / "traj").mkdir(exist_ok=True); fn = HERE / f"{name}.json"
    if fn.exists():
        print("done already", fn); return
    import gym
    import torch
    from einops import rearrange
    W, slow, ev = world(a.maze)
    from planning.gd import GDPlanner
    S, EP, dv = map_states(ev); H = slow_of(slow, level1(W, S, a.seen)); pg = fit_map(H, S, EP, dv, a.ladder)
    ex = S[pg.ex_idx]; sub = torch.as_tensor(slow_of(slow, W.encode_states(ex)), device=W.device)                  # the places, as level-2 latents in this maze
    rule = json.loads(Path("C:/hjepa/results/pointmaze_ts/level2/closed_test_oracle.json").read_text())["rule"]; w = np.array([rule[k] for k in NAMES])
    print(f"map {pg.K} places", flush=True)
    planner = GDPlanner(horizon=5, action_noise=0.0, sample_type="zero", lr=0.1, opt_steps=100, eval_every=-1, wm=W.wm, action_dim=10, objective_fn=slow.objective,
                        preprocessor=W.pre, evaluator=ev._EvalStub(), wandb_run=ev._Dummy(), log_filename=None)
    planner.device = W.device
    seeds = [a.seed * i + 1 for i in range(n)]; envs = [gym.make("point_maze_medium").unwrapped for _ in range(n)]
    init, goal = map(np.array, zip(*[e.sample_random_init_goal_states(s) for e, s in zip(envs, seeds)]))
    for e, sd, s0 in zip(envs, seeds, init):
        e.prepare(sd, s0)
    gf = W.render_states(goal); zg = W.encode_frames(gf, goal); hg = slow_of(slow, zg)
    F0, S0 = np.zeros((pg.K, pg.K)), np.zeros((pg.K, pg.K)); ag = []
    success, t_succ = np.zeros(n, bool), np.full(n, -1); pos = np.full((n, a.budget * 5 + 1, 2), np.nan, np.float32); pos[:, 0] = init[:, :2]
    tgt, route = np.full((n, a.budget, 2), np.nan, np.float32), np.full((n, a.budget, 48, 2), np.nan, np.float32); loc, who, t0 = [], np.zeros(2, int), time.time()
    for g0 in range(0, n, G):
        grp = np.arange(g0, min(g0 + G, n)); memo = None
        for k in grp:
            m = S2(pg, a.belief, w); m.F, m.S = F0.copy(), S0.copy(); m.new_task(pg.goal_places(hg[k])); ag.append(m)
        for it in range(a.budget):
            st = np.array([np.concatenate([envs[k].data.qpos, envs[k].data.qvel]) for k in grp]); fr = W.render_states(st); z = W.encode_frames(fr, st); h = slow_of(slow, z)
            slow.plan(z, zg[grp], st)                                # level 2's own plan, kept where S2 has nothing to say
            for b, k in enumerate(grp):
                if success[k]:
                    continue
                s = int(pg.posterior(h[b]).argmax()); t = ag[k].step(s); loc.append(np.linalg.norm(ex[s, :2] - st[b, :2])); who[int(t is not None)] += 1
                if t is None:
                    tgt[k, it] = goal[k, :2]
                else:
                    slow.sub[b] = sub[t]; tgt[k, it] = ex[t, :2]; r = ag[k].route(s); route[k, it, :len(r)] = ex[r, :2]
            acts, _ = planner.plan({"visual": fr[:, None], "proprio": st[:, None].astype(np.float32)}, {"visual": gf[grp][:, None], "proprio": goal[grp][:, None].astype(np.float32)}, actions=memo)
            acts = acts.detach(); memo = acts[:, 1:]; a1 = W.pre.denormalize_actions(rearrange(acts[:, :1].cpu(), "b t (f d) -> b (t f) d", f=5)).numpy()
            for b, k in enumerate(grp):
                if success[k]:
                    continue
                for j, u in enumerate(a1[b]):
                    envs[k].step(u); pos[k, it * 5 + j + 1] = envs[k].data.qpos[:2]
                if np.linalg.norm(envs[k].data.qpos[:2] - goal[k, :2]) < 0.5:
                    success[k], t_succ[k] = True, it + 1
            if it % 10 == 9:
                print(f"tasks {grp[0]}-{grp[-1]} it {it + 1} solved {success[grp].sum()}/{len(grp)} {time.time() - t0:.0f}s", flush=True)
            if success[grp].all():
                break
        if a.memory == "life":                                      # what the whole group lived through, failures included
            F0, S0 = F0 + sum(ag[k].F - F0 for k in grp), S0 + sum(ag[k].S - S0 for k in grp)
    loc = np.array(loc); hops = [int(sum(m.S.sum() for m in ag)), int(sum(m.F.sum() for m in ag))] if a.memory == "ind" else [int(S0.sum()), int(F0.sum())]
    res = dict(args=vars(a), places=int(pg.K), success=success.tolist(), t_success=t_succ.tolist(), solved=int(success.sum()), hops_ok_failed=hops,
               place_error_median=round(float(np.median(loc)), 2), place_wrong_by_1=round(float((loc > 1).mean()), 3), steps_by_slow_planner_and_s2=who.tolist(), wall_s=round(time.time() - t0))
    np.savez_compressed(HERE / "traj" / f"{name}.npz", pos=pos, target=tgt, route=route, goal=goal[:, :2], success=success, t_success=t_succ, maze=envs[0].str_maze_spec)
    fn.write_text(json.dumps(res)); print("RESULT", name, {k: v for k, v in res.items() if k not in ("args", "success", "t_success")}, flush=True)


if __name__ == "__main__":
    main()


