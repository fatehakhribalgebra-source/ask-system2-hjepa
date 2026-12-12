# Copied from experiments/pointmaze_ts/eval_s2.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""System 2 over the lab's released PointMaze-medium world model (machine B, 2 Dec 2026).

Reflex = the lab's MPC-GD (GDPlanner: horizon 5 model steps, 100 Adam steps, lr 0.1, zero init, objective on the
visual latent of the target only), replanned every model step (= 5 env steps), unchanged.
System 2 picks the target: the final goal (baseline 'mpc'), or the REAL exemplar of the next place on its route.

Tasks: long-range, start and goal in random maze cells (the lab's sample_random_init_goal_states, eval seed per
task = seed * n + 1 as in plan.py). Success: within 0.5 of the goal xy at any model step within the budget.
Dev seeds 42/43; test seeds 100/101/102 only on the frozen design.

Memory (place graphs only: lived moves and reflex successes / failures; the data counts never change):
  independent  (default) every task starts from the map fitted on the data                          -> suffix _ind
               (_ind<G> with --group G: the batch size changes GPU rounding and so the paths; compare lifelong with
               independent at the SAME group size)
  lifelong     tasks run in groups of --group; inside a group every task has its own copy, after the group what all
               of them lived through (failed tasks too) is added to the memory the next group starts from. The memory
               is saved, and --memory-from <result stem> starts from another run's final memory      -> suffix _life<G>
  shared       what all runs before 3 Dec did by accident: the parallel tasks write into ONE store while they run, so
               a task's result depends on the tasks beside it. Kept only to reproduce those numbers  -> no suffix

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
from ask.system2.safe_runtime import StepMeter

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


def level_objective(level_name, device):
    """MPC-GD's objective in a trained level's latent: |head(predicted lab latent) - head(target lab latent)|^2, last
    step only, as the lab's own objective. The lab's predictor is unchanged; the fast head is laid out like the maze."""
    from experiments.pointmaze_ts.train_levels import Level
    st = torch.load(ROOT / "checkpoints" / "ts_levels" / f"{level_name}.pt", map_location="cpu", weights_only=False)
    sd = {k[5:]: v.float() for k, v in st["model"].items() if k.startswith("head.")}
    head = Level(10, D=st["args"]["D"], hist=2).head
    head.load_state_dict(sd); head.to(device).eval().requires_grad_(False)

    def f(pred, tgt, step=None):
        return (head(pred["visual"][:, -1].flatten(1)) - head(tgt["visual"][:, -1].flatten(1))).pow(2).mean(1)
    return f


def load_many(W, tag):
    """our many-maze world model (train_many.py) in place of the lab's weights; DINOv2 is the same"""
    st = torch.load(ROOT / "checkpoints" / "ts_many" / f"{tag}.pt", map_location="cpu", weights_only=False)["model"]
    for k, m in dict(projector=W.wm.encoder.projector, predictor=W.wm.predictor, action=W.wm.action_encoder, proprio=W.wm.proprio_encoder).items():
        m.load_state_dict({n: x.float() if x.is_floating_point() else x for n, x in st[k].items()})
    W.wm.eval()


class SlowPlanner:
    """Level 2 of our H-JEPA (slow_many.py): gradient descent on H big steps (K model steps each) towards the goal in the slow latent, scored
    on all H steps; the state it expects after the FIRST big step is the subgoal, which level 1 must match after K model steps.
    The speed at the start of later big steps is not known: 0 (the average) is used."""

    def __init__(self, name, W, H=3, steps=100, lr=0.1):
        from experiments.pointmaze_ts.slow_many import SlowMany
        st = torch.load(ROOT / "checkpoints" / "ts_many" / f"{name}.pt", map_location="cpu", weights_only=False)
        self.m = SlowMany(**st["net"]); self.m.load_state_dict({k: v.float() for k, v in st["model"].items()}); self.m.to(W.device).eval().requires_grad_(False)
        self.W, self.K, self.H, self.steps, self.lr, self.sub = W, st["net"]["K"], H, steps, lr, None
        f = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=W.device).flatten(); am, as_ = f(W.pre.action_mean)[:2], f(W.pre.action_std)[:2]
        self.lo, self.hi = ((-1 - am) / as_).repeat(5 * self.K), ((1 - am) / as_).repeat(5 * self.K); self.pm, self.ps = f(W.pre.proprio_mean), f(W.pre.proprio_std)

    def plan(self, z, zg, state):
        """z, zg: level-1 latents (n, 384) now and of the goal; state (n, 4)"""
        f = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.W.device); h0, hg = self.m.encode(f(z)), self.m.encode(f(zg)); v = torch.zeros(len(h0), self.H, 2, device=h0.device); v[:, 0] = ((f(state) - self.pm) / self.ps)[:, 2:]
        u = torch.zeros(len(h0), self.H, 10 * self.K, device=h0.device, requires_grad=True); o = torch.optim.Adam([u], self.lr)
        for i in range(self.steps + 1):
            h = h0[:, None]
            for t in range(self.H):
                h = torch.cat([h, self.m.pred(h, torch.cat([u[:, :t + 1].clamp(self.lo, self.hi), v[:, :t + 1]], -1))[:, -1:]], 1)
            if i == self.steps:
                break
            loss = (h[:, 1:] - hg[:, None]).pow(2).mean((1, 2)).sum(); o.zero_grad(); loss.backward(); o.step()
        self.sub = h[:, 1].detach()

    def objective(self, pred, tgt, step=None):
        return (self.m.encode(pred["visual"][:, self.K].flatten(1)) - self.sub).pow(2).mean(1)


def build_s2(name, Z, S, EP, is_dev, seed=0):
    if name == "mpc":
        return None
    if name == "v1":
        from ask.system2.rgm_paper import PaperRGM
        m = PaperRGM.fit(Z[~is_dev], EP[~is_dev], k=64, seed=seed)
        Ztr = Z[~is_dev]
        # data index of each state's exemplar (PaperRGM keeps the latent; we need its env state to render it)
        idx_tr = np.flatnonzero(~is_dev)
        ex_idx = np.array([idx_tr[np.abs(Ztr - e[None]).sum(1).argmin()] for e in m.ex])
        m.ex_idx = ex_idx
        return m
    from ask.system2.place_graph import PlaceGraph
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
    ap.add_argument("--memory", choices=["independent", "lifelong", "shared"], default="independent")
    ap.add_argument("--group", type=int, default=0, help="tasks run in parallel (0 = all; lifelong default 10)")
    ap.add_argument("--memory-from", default="", help="lifelong: result stem whose final memory to start from")
    ap.add_argument("--reflex-level", default="lab", help="lab | trained level whose latent MPC-GD is scored in")
    ap.add_argument("--maze", default="original", help="original | closed | shortcut | new (mazes.py); the map is always the original's")
    ap.add_argument("--score", choices=["last", "all"], default="last", help="MPC-GD: distance to the target at the last imagined step (the lab's), or the mean over all of them")
    ap.add_argument("--wm", default="lab", help="lab | our many-maze model, e.g. long_f05 (checkpoints/ts_many)")
    ap.add_argument("--slow", default="", help="level 2 above level 1, e.g. slow_K4_w0.5 (needs --wm, --s2 mpc)")
    ap.add_argument("--lookahead", type=int, default=1, help="place graphs: aim this many places ahead on the route (1 = the next place)")
    a = ap.parse_args()
    from experiments.pointmaze_ts.mazes import set_maze
    set_maze(a.maze)                                               # before World()
    assert (a.wm == "lab" or a.s2 == "mpc") and (not a.slow or a.wm != "lab"), "our model: no map yet (the maps are made from the lab's latents)"
    G = a.group or (10 if a.memory == "lifelong" else a.n_evals)
    is_pg = a.s2.startswith("pg_")
    if a.memory_from and a.memory != "lifelong":
        ap.error("--memory-from needs --memory lifelong")
    mem_sfx = "" if not is_pg else {"shared": "", "independent": "_ind" if G >= a.n_evals else f"_ind{G}", "lifelong": f"_life{G}"}[a.memory]
    out = ROOT / "results" / "pointmaze_ts" / "s2"; out.mkdir(parents=True, exist_ok=True)
    lvl = "" if a.map_level == "lab" else f"_L{a.map_level}"
    lvl += "" if a.reflex_level == "lab" else f"_R{a.reflex_level.split('_')[0]}"
    lvl += "" if a.maze == "original" else f"_M{a.maze}"
    lvl += "" if a.lookahead == 1 else f"_A{a.lookahead}"
    assert a.score == "last" or (not a.slow and a.reflex_level == "lab")
    lvl = ("" if a.score == "last" else "_ALL") + ("" if a.wm == "lab" else f"_W{a.wm}") + (f"_S{a.slow}" if a.slow else "") + lvl
    fn = out / f"{a.s2}{lvl}_s{a.seed}_n{a.n_evals}_b{a.budget}{mem_sfx}{a.tag}.json"
    if fn.exists():
        print("done already:", fn); return

    W = World()
    if a.wm != "lab":
        load_many(W, a.wm)
    slow = SlowPlanner(a.slow, W) if a.slow else None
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
    if is_pg:
        s2.lookahead = a.lookahead
    t_fit = time.time() - t0
    fit_info = {}
    if s2 is not None and hasattr(s2, "K"):
        fit_info = dict(K=int(s2.K), merge_curve=getattr(s2, "merge_curve", None))
    print(f"[s2] {a.s2} fitted in {t_fit:.1f}s {fit_info}", flush=True)

    planner = GDPlanner(horizon=5, action_noise=0.0, sample_type="zero", lr=0.1, opt_steps=a.opt_steps, eval_every=-1,
                        wm=W.wm, action_dim=10, objective_fn=slow.objective if slow else (create_objective_fn(alpha=0, base=2, mode="last") if a.score == "last" else lambda p, t, step=None: (p["visual"][:, 1:] - t["visual"]).pow(2).flatten(1).mean(1))
                        if a.reflex_level == "lab" else level_objective(a.reflex_level, W.device),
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
    MEM = ("ne", "succ", "fail")                                   # lived moves, reflex successes, reflex failures
    if a.memory_from:
        with np.load(out / "memory" / f"{a.memory_from}.npz") as m:
            assert m["ne"].shape == s2.ne.shape and np.array_equal(m["n0"], s2.n0), "memory of a different map"
            for key in MEM:
                setattr(s2, key, m[key].copy())
    agents = [None] * n

    success = np.zeros(n, bool); t_succ = np.full(n, -1)
    reasons = [dict() for _ in range(n)]
    # replay record (does not touch the rollout): ball path per env step, target and planned route per model step.
    # NaN = episode already over / no route. Drawn by experiments/pointmaze_ts/make_replays.py
    MAX_ROUTE = 48
    rec_pos = np.full((n, a.budget * 5 + 1, 2), np.nan, np.float32); rec_pos[:, 0] = init[:, :2]
    rec_tgt = np.full((n, a.budget, 2), np.nan, np.float32)
    rec_route = np.full((n, a.budget, MAX_ROUTE, 2), np.nan, np.float32)
    meter = StepMeter(ROOT / "logs" / "jobs" / f"eval_s2_{fn.stem}.meter.json")
    lived = []                                                     # memory size before each group
    for g0 in range(0, n, G):
        grp = np.arange(g0, min(g0 + G, n))                        # global task ids; b = position in the batch
        for k in grp:
            if s2 is None:
                continue
            agents[k] = copy.deepcopy(s2) if hasattr(s2, "levels") else copy.copy(s2)
            agents[k].reset()
            if is_pg and a.memory != "shared":
                for key in MEM:                                    # copy.copy shares the arrays: give each task its own
                    setattr(agents[k], key, getattr(s2, key).copy())
        if is_pg:
            lived.append({key: float(getattr(s2, key).sum()) for key in MEM})
        memo = None
        for it in range(a.budget):
            st = np.array([np.concatenate([envs[k].data.qpos, envs[k].data.qvel]) for k in grp])
            fr = W.render_states(st)
            z = g(W.encode_frames(fr, st))
            if s2 is not None and it % every == 0:                 # System 2 ticks on its own level's clock
                for b, k in enumerate(grp):
                    if success[k]:
                        continue
                    ag = agents[k]
                    idx, info = ag.step(z[b], zg[k])
                    if idx is not None and hasattr(ag, "levels"):  # v1 (PaperRGM) returns a state id
                        idx = int(ag.ex_idx[idx])
                    r = info.get("reason", "target")
                    reasons[k][r] = reasons[k].get(r, 0) + 1
                    tgt_state[k] = S[idx] if idx is not None else goal[k]
            for k in grp:
                if success[k]:
                    continue
                ag = agents[k]
                rec_tgt[k, it] = tgt_state[k, :2]
                if ag is not None and ag.plan is not None:
                    r = [int(ag.ex_idx[p]) for p in ag.plan[ag.ptr:]][:MAX_ROUTE]
                    rec_route[k, it, :len(r)] = S[r, :2]
            tf = W.render_states(tgt_state[grp])
            obs0 = {"visual": fr[:, None], "proprio": st[:, None].astype(np.float32)}
            obsg = {"visual": tf[:, None], "proprio": tgt_state[grp][:, None].astype(np.float32)}
            if slow:
                slow.plan(z, zg[grp], st)
            acts, _ = planner.plan(obs0, obsg, actions=memo)
            acts = acts.detach()
            memo = acts[:, 1:]
            a1 = rearrange(acts[:, :1].cpu(), "b t (f d) -> b (t f) d", f=5)
            a1 = W.pre.denormalize_actions(a1).numpy()
            for b, k in enumerate(grp):
                if success[k]:
                    continue
                e = envs[k]
                for j, act in enumerate(a1[b]):
                    e.step(act)
                    rec_pos[k, it * 5 + j + 1] = e.data.qpos[:2]
                if np.linalg.norm(e.data.qpos[:2] - goal[k, :2]) < 0.5:
                    success[k] = True; t_succ[k] = it + 1
            meter.step()
            print(f"tasks {grp[0]}-{grp[-1]} it {it + 1}/{a.budget} success {success[grp].mean():.2f}  {time.time() - t0:.0f}s", flush=True)
            if success[grp].all():
                break
        if is_pg and a.memory == "lifelong":                       # everything the group lived through, failures included
            for key in MEM:
                base = getattr(s2, key)
                setattr(s2, key, base + sum(getattr(agents[k], key) - base for k in grp))
    if is_pg and a.memory == "lifelong":
        (out / "memory").mkdir(exist_ok=True)
        np.savez_compressed(out / "memory" / f"{fn.stem}.npz", n0=s2.n0, **{key: getattr(s2, key) for key in MEM})
    dist0 = np.linalg.norm(init[:, :2] - goal[:, :2], axis=1)
    res = dict(s2=a.s2, seed=a.seed, n_evals=n, budget=a.budget, opt_steps=a.opt_steps,
               memory=a.memory if is_pg else None, reflex_level=a.reflex_level, wm=a.wm, slow=a.slow, score=a.score, maze=a.maze, lookahead=a.lookahead, group=G, memory_from=a.memory_from, lived_before_group=lived,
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
