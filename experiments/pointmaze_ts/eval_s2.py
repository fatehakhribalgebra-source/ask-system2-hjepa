"""System 2 over the lab's released PointMaze-medium world model (machine B, 2 Dec 2026).

Reflex = the lab's MPC-GD (GDPlanner: horizon 5 model steps, 100 Adam steps, lr 0.1, zero init, objective on the
visual latent of the target only), replanned every model step (= 5 env steps), unchanged.
System 2 picks the target: the final goal (baseline 'mpc'), or the REAL exemplar of the next place on its route.

Tasks: long-range, start and goal in random maze cells (the lab's sample_random_init_goal_states, eval seed per
task = seed * n + 1 as in plan.py). Success: within 0.5 of the goal xy at any model step within the budget.
Dev seeds 42/43; test seeds 100/101/102 only on the frozen design.

python experiments/pointmaze_ts/eval_s2.py --s2 v1 --seed 42 [--n-evals 50 --budget 60]
-> results/pointmaze_ts/s2/<s2>_s<seed>_n<n>_b<budget>.json
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from einops import rearrange

from experiments.pointmaze_ts.ts_world import ROOT, World
from system2.safe_runtime import StepMeter

LADDER = {   # v1 -> +B -> +A -> +C -> +D -> +regions -> +F   (each adds to the previous)
    "pg_v1like": dict(dwell=False, planner="bfs", merge=False, rho=False, regions=False, hold="timer"),
    "pg_B": dict(dwell=True, planner="bfs", merge=False, rho=False, regions=False, hold="timer"),
    "pg_BA": dict(dwell=True, planner="dijkstra", merge=False, rho=False, regions=False, hold="timer"),
    "pg_BAC": dict(dwell=True, planner="dijkstra", merge=True, rho=False, regions=False, hold="timer"),
    "pg_BACD": dict(dwell=True, planner="dijkstra", merge=True, rho=True, regions=False, hold="timer"),
    "pg_BACDR": dict(dwell=True, planner="dijkstra", merge=True, rho=True, regions=True, hold="timer"),
    "pg_BACDRF": dict(dwell=True, planner="dijkstra", merge=True, rho=True, regions=True, hold="posterior"),
}


class _EvalStub:
    frameskip = 5


class _Dummy:
    def log(self, *a, **k):
        pass


def load_map_data(dev_frac=0.1):
    d = ROOT / "data" / "ts_latents"
    Z = np.load(d / "medium_train_z.npy", mmap_mode="r")
    S = np.load(d / "medium_train_state.npy", mmap_mode="r")
    EP = np.load(d / "medium_train_ep.npy")
    eps = np.unique(EP)
    rng = np.random.default_rng(0)
    dev_eps = set(rng.choice(eps, int(len(eps) * dev_frac), replace=False).tolist())
    is_dev = np.isin(EP, list(dev_eps))
    return np.asarray(Z), np.asarray(S), EP, is_dev


def load_head(level_name):
    """head of a trained level (experiments/pointmaze_ts/train_levels.py) as a numpy function z(384) -> g(z)."""
    from experiments.pointmaze_ts.train_levels import Level
    full = ROOT / "data" / "ts_levels" / level_name / "ckpt.pt"
    if full.exists():
        st = torch.load(full, map_location="cpu", weights_only=False)
    else:                                   # committed fp16 copy (checkpoints/ts_levels/<name>.pt), e.g. on a new machine
        st = torch.load(ROOT / "checkpoints" / "ts_levels" / f"{level_name}.pt", map_location="cpu", weights_only=False)
        st["model"] = {k: v.float() for k, v in st["model"].items()}
    a = st["args"]
    K = 1 if a["level"] == "fast" else a["K"]
    m = Level(10 * K, D=a["D"], hist=20 if K == 1 else 20 // K, lam=a["lam"])
    m.load_state_dict(st["model"]); m.eval()

    @torch.no_grad()
    def g(z):
        z = np.asarray(z, np.float32)
        return np.concatenate([m.encode(torch.as_tensor(z[i:i + 8192])).numpy() for i in range(0, len(z), 8192)])
    return g, K


def build_s2(name, Z, S, EP, is_dev, seed=0):
    if name == "mpc":
        return None
    if name == "v1":
        from system2.rgm_paper import PaperRGM
        m = PaperRGM.fit(Z[~is_dev], EP[~is_dev], k=64, seed=seed)
        Ztr = Z[~is_dev]
        # data index of each state's exemplar (PaperRGM keeps the latent; we need its env state to render it)
        idx_tr = np.flatnonzero(~is_dev)
        ex_idx = np.array([idx_tr[np.abs(Ztr - e[None]).sum(1).argmin()] for e in m.ex])
        m.ex_idx = ex_idx
        return m
    from system2.place_graph import PlaceGraph
    pg = PlaceGraph(seed=seed, **LADDER[name])
    pg.fit(Z[~is_dev], EP[~is_dev], Z_dev=Z[is_dev], EP_dev=EP[is_dev])
    pg.ex_idx = np.flatnonzero(~is_dev)[pg.ex_idx]                  # place exemplar -> index into the full arrays
    return pg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", default="mpc", help="mpc | v1 | " + " | ".join(LADDER))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-evals", type=int, default=50)
    ap.add_argument("--budget", type=int, default=60, help="model steps (x5 env steps)")
    ap.add_argument("--opt-steps", type=int, default=100)
    ap.add_argument("--tag", default="")
    ap.add_argument("--map-level", default="lab", help="lab | <trained level name> (data/ts_levels/<name>)")
    a = ap.parse_args()
    out = ROOT / "results" / "pointmaze_ts" / "s2"; out.mkdir(parents=True, exist_ok=True)
    lvl = "" if a.map_level == "lab" else f"_L{a.map_level}"
    fn = out / f"{a.s2}{lvl}_s{a.seed}_n{a.n_evals}_b{a.budget}{a.tag}.json"
    if fn.exists():
        print("done already:", fn); return

    W = World()
    import gym
    from planning.gd import GDPlanner
    from planning.objectives import create_objective_fn

    Z, S, EP, is_dev = load_map_data()
    g, every = (lambda z: np.asarray(z, np.float32)), 1
    if a.map_level != "lab":                                       # map on a trained level's latent
        g, every = load_head(a.map_level)
    Zm, Sm, EPm, devm, keep = g(Z), S, EP, is_dev, np.arange(len(Z))
    if every > 1:                                                  # slow level: every K-th latent of each episode
        T = (EP == EP[0]).sum()
        keep = np.flatnonzero((np.arange(len(Z)) % T) % every == 0)
        Zm, Sm, EPm, devm = Zm[keep], S[keep], EP[keep], is_dev[keep]
    t0 = time.time()
    s2 = build_s2(a.s2, Zm, Sm, EPm, devm, seed=0)
    if s2 is not None:
        s2.ex_idx = keep[s2.ex_idx]                                # exemplar -> index into the full S
    t_fit = time.time() - t0
    fit_info = {}
    if s2 is not None and hasattr(s2, "K"):
        fit_info = dict(K=int(s2.K), merge_curve=getattr(s2, "merge_curve", None))
    print(f"[s2] {a.s2} fitted in {t_fit:.1f}s {fit_info}", flush=True)

    planner = GDPlanner(horizon=5, action_noise=0.0, sample_type="zero", lr=0.1, opt_steps=a.opt_steps, eval_every=-1,
                        wm=W.wm, action_dim=10, objective_fn=create_objective_fn(alpha=0, base=2, mode="last"),
                        preprocessor=W.pre, evaluator=_EvalStub(), wandb_run=_Dummy(), log_filename=None)
    planner.device = W.device

    # tasks, exactly as plan.py does for goal_source=random_state
    n = a.n_evals
    seeds = [a.seed * i + 1 for i in range(n)]
    envs = [gym.make("point_maze_medium").unwrapped for _ in range(n)]
    init, goal = zip(*[e.sample_random_init_goal_states(sd) for e, sd in zip(envs, seeds)])
    init, goal = np.array(init), np.array(goal)
    for e, sd, s0 in zip(envs, seeds, init):
        e.prepare(sd, s0)
    g_frames = W.render_states(goal)
    zg = g(W.encode_frames(g_frames, goal))
    tgt_state = goal.copy()
    agents = [None if s2 is None else (copy.copy(s2) if not hasattr(s2, "levels") else copy.deepcopy(s2)) for _ in range(n)]
    for ag in agents:
        if ag is not None:
            ag.reset()

    success = np.zeros(n, bool); t_succ = np.full(n, -1)
    reasons = [dict() for _ in range(n)]
    memo = None
    # replay record (does not touch the rollout): ball path per env step, target and planned route per model step.
    # NaN = episode already over / no route. Drawn by experiments/pointmaze_ts/make_replays.py
    MAX_ROUTE = 48
    rec_pos = np.full((n, a.budget * 5 + 1, 2), np.nan, np.float32); rec_pos[:, 0] = init[:, :2]
    rec_tgt = np.full((n, a.budget, 2), np.nan, np.float32)
    rec_route = np.full((n, a.budget, MAX_ROUTE, 2), np.nan, np.float32)
    meter = StepMeter(ROOT / "logs" / "jobs" / f"eval_s2_{fn.stem}.meter.json")
    for it in range(a.budget):
        st = np.array([np.concatenate([e.data.qpos, e.data.qvel]) for e in envs])
        fr = W.render_states(st)
        z = g(W.encode_frames(fr, st))
        if s2 is not None and it % every == 0:                     # System 2 ticks on its own level's clock
            for k, ag in enumerate(agents):
                if success[k]:
                    continue
                idx, info = ag.step(z[k], zg[k])
                if idx is not None and hasattr(ag, "levels"):      # v1 (PaperRGM) returns a state id
                    idx = int(ag.ex_idx[idx])
                r = info.get("reason", "target")
                reasons[k][r] = reasons[k].get(r, 0) + 1
                tgt_state[k] = S[idx] if idx is not None else goal[k]
        for k, ag in enumerate(agents):
            if success[k]:
                continue
            rec_tgt[k, it] = tgt_state[k, :2]
            if ag is not None and ag.plan is not None:
                r = [int(ag.ex_idx[p]) for p in ag.plan[ag.ptr:]][:MAX_ROUTE]
                rec_route[k, it, :len(r)] = S[r, :2]
        tf = W.render_states(tgt_state)
        obs0 = {"visual": fr[:, None], "proprio": st[:, None].astype(np.float32)}
        obsg = {"visual": tf[:, None], "proprio": tgt_state[:, None].astype(np.float32)}
        acts, _ = planner.plan(obs0, obsg, actions=memo)
        acts = acts.detach()
        memo = acts[:, 1:]
        a1 = rearrange(acts[:, :1].cpu(), "b t (f d) -> b (t f) d", f=5)
        a1 = W.pre.denormalize_actions(a1).numpy()
        for k, e in enumerate(envs):
            if success[k]:
                continue
            for j, act in enumerate(a1[k]):
                e.step(act)
                rec_pos[k, it * 5 + j + 1] = e.data.qpos[:2]
            if np.linalg.norm(e.data.qpos[:2] - goal[k, :2]) < 0.5:
                success[k] = True; t_succ[k] = it + 1
        meter.step()
        print(f"it {it + 1}/{a.budget} success {success.mean():.2f}  {time.time() - t0:.0f}s", flush=True)
        if success.all():
            break
    dist0 = np.linalg.norm(init[:, :2] - goal[:, :2], axis=1)
    res = dict(s2=a.s2, seed=a.seed, n_evals=n, budget=a.budget, opt_steps=a.opt_steps,
               success_rate=float(success.mean()), success=success.tolist(), t_success=t_succ.tolist(),
               start_goal_dist=dist0.round(3).tolist(), fit=fit_info, fit_s=round(t_fit, 1),
               wall_s=round(time.time() - t0, 1), meter=meter.write(), reasons=reasons,
               stats=[ag.stats for ag in agents] if s2 is not None and hasattr(s2, "stats") else None)
    (out / "traj").mkdir(exist_ok=True)
    np.savez_compressed(out / "traj" / f"{fn.stem}.npz", pos=rec_pos, target=rec_tgt, route=rec_route, goal=goal[:, :2],
                        success=success, t_success=t_succ, maze=envs[0].str_maze_spec)
    fn.write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"RESULT {a.s2} seed {a.seed}: {success.mean():.3f}  -> {fn}", flush=True)


if __name__ == "__main__":
    main()
