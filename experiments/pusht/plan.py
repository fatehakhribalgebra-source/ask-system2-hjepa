"""Planning to goal images on Push-T: geometry only against geometry + content. 16 Dec 2026.

Protocol of arXiv 2611.35007 (App. C.3, PushT) on DINO-WM's env and held-out episodes: the goal is the image 25 env steps after the
start, reached by replaying the episode's own actions in the env. CEM (200 samples, 30 elites, 30 iterations), horizon 5 model
steps, the first model step (5 env steps) is executed, then it plans again from the new image; at most 100 env steps. Actions are
clamped to +-4 (normalised). Cost: the last predicted state for the first 4 plans, then all predicted states with weights 2^t
(the lab's "staged" objective). Success = DINO-WM's: agent and block within 20 px and the block angle within pi / 9, checked after
every executed model step. The planner sees images only; the true state is used for scoring.

--cost (same model, same starts, goals and planner noise, so the runs are paired):
  geometry   distance of the predicted to the goal geometry token
  content    distance of the predicted to the goal DINOv2 tokens
  both       geometry + w * content, each divided by its distance between two random training states
  head       no content anywhere: the where head with its own small predictor (the paper's geometry-only world model)

--goal 50: goals twice as far (not part of the standard test, reported apart). Everything else stays: horizon 5 model steps, 100 env steps.

python experiments/pusht/plan.py --model checkpoints/pusht/joint_fp16.pt --cost both --seeds 100 101 102
-> results/pusht/planning/<name>.json
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from experiments.pusht.data import ACTION_MEAN, ACTION_STD, SKIP, SRC, Split
from experiments.pusht.train_geometry import HIST_HEAD, load_geometry
from experiments.pusht.world_model import Content, load_world_model

GOAL, HORIZON, BUDGET, BOUND = 25, 5, 100, 4.0


def make_env():
    """DINO-WM's PushTWrapper, as released (its package's __init__ would also load the MuJoCo mazes, so it is skipped)."""
    lab = ROOT / "third_party/temporal-straightening"
    if str(lab) not in sys.path:
        sys.path.append(str(lab))
        pkg = types.ModuleType("env")
        pkg.__path__ = [str(lab / "env")]
        sys.modules["env"] = pkg
    from env.pusht.pusht_wrapper import PushTWrapper
    return PushTWrapper(with_velocity=True, with_target=True)


def raw_actions(a):
    return a.reshape(-1, 2) * ACTION_STD + ACTION_MEAN


def episodes(seed, n, env, dist=GOAL):
    """start state, goal state and goal image of n tasks from the held-out episodes."""
    d, rng = SRC / "val", np.random.default_rng(seed)
    st = np.concatenate([torch.load(d / f, weights_only=True).float().numpy() for f in ("states.pth", "velocities.pth")], -1)
    act, ln = torch.load(d / "rel_actions.pth", weights_only=True).float().numpy() / 100.0, Split("val").ep_len
    ok, out = np.where(ln > dist)[0], []
    for _ in range(n):
        e = rng.choice(ok)
        t = rng.integers(0, ln[e] - dist)
        obs, s = env.rollout(seed, st[e, t], act[e, t:t + dist])
        out.append(dict(episode=int(e), t=int(t), start=st[e, t], goal=s[-1], goal_img=obs["visual"][-1]))
    return out


class Joint:
    def __init__(self, path, cost, w):
        self.m, st = load_world_model(ROOT / path)
        self.geo, self.content = load_geometry(ROOT / st["geometry"]), Content(self.m.cfg["grid"])
        self.cost, self.w = cost, w
        self.chunk = 600_000 // (self.m.n * self.m.cfg["depth"])    # candidates at a time: about 6 GB of key-value cache at width 512

    def encode(self, px):
        with torch.autocast("cuda", torch.bfloat16):
            g = self.geo.encode(px)
        return self.m.units(self.content(px), g.float())

    def distance(self, z, goal, acts):
        """z, goal: (c, g) with one row per sample; -> (N, K) cost of every predicted state."""
        pc, pg = self.m.rollout(*z, acts)
        out = 0
        if self.cost in ("geometry", "both"):
            out = out + (pg.float() - goal[1][:, None]).pow(2).mean(-1) / self.m.g_pair
        if self.cost in ("content", "both"):
            out = out + (1 if self.cost == "content" else self.w) * (pc.float() - goal[0][:, None]).pow(2).mean((-2, -1)) / self.m.c_pair
        return out


class Head:
    """the where head with the small predictor it was trained with."""

    def __init__(self, path):
        self.m, self.chunk = load_geometry(ROOT / path), 10000

    def encode(self, px):
        with torch.autocast("cuda", torch.bfloat16):
            return (self.m.encode(px).float(),)

    def distance(self, z, goal, acts):
        zs = [z[0]]
        for k in range(acts.shape[1]):
            lo = max(0, k + 1 - HIST_HEAD)
            zs.append(self.m.pred(torch.stack(zs[lo:], 1), acts[:, lo:k + 1])[:, -1].float())
        return (torch.stack(zs[1:], 1) - goal[0][:, None]).pow(2).mean(-1)


@torch.no_grad()
def cem(model, z, goal, mu, plan_no, a, gen):
    """z, goal: tuples of (E, ...); mu (E, K, 10) -> the planned actions (E, K, 10)."""
    E, K = mu.shape[:2]
    sig = torch.ones_like(mu)
    wt = 2.0 ** torch.arange(K, device="cuda")
    wt = wt / wt.sum() if plan_no >= K - 1 else torch.eye(K, device="cuda")[-1]
    rep = lambda q: q.repeat_interleave(a.samples, 0)
    zr, gr = [rep(q) for q in z], [rep(q) for q in goal]
    for _ in range(a.iters):
        x = mu[:, None] + sig[:, None] * torch.randn(E, a.samples, K, mu.shape[-1], device="cuda", generator=gen)
        x[:, 0] = mu
        x = x.clamp(-BOUND, BOUND)
        f, cost = x.flatten(0, 1), []
        for i in range(0, len(f), model.chunk):
            s = slice(i, i + model.chunk)
            with torch.autocast("cuda", torch.bfloat16):
                cost.append(model.distance([q[s] for q in zr], [q[s] for q in gr], f[s]) @ wt)
        top = torch.cat(cost).reshape(E, -1).topk(a.elites, largest=False).indices
        el = x.gather(1, top[..., None, None].expand(-1, -1, K, x.shape[-1]))
        mu, sig = el.mean(1), el.std(1)
    return mu


def run_seed(model, seed, a, envs):
    tasks, gen = episodes(seed, a.n, envs[0], a.goal), torch.Generator("cuda").manual_seed(seed)
    img = np.stack([env.prepare(seed, t["start"])[0]["visual"] for env, t in zip(envs, tasks)])
    goal = model.encode(torch.from_numpy(np.stack([t["goal_img"] for t in tasks])).cuda())
    state = np.stack([t["start"] for t in tasks])
    done, steps = np.zeros(a.n, bool), np.full(a.n, -1)
    mu = torch.zeros(a.n, HORIZON, SKIP * 2, device="cuda")
    path = [[s[:5].tolist()] for s in state]
    for p in range(BUDGET // SKIP):
        live = np.where(~done)[0]
        if not len(live):
            break
        i = torch.from_numpy(live).cuda()
        z = model.encode(torch.from_numpy(img[live]).cuda())
        plan = cem(model, z, [q[i] for q in goal], mu[i], p, a, gen)
        mu[i] = torch.cat([plan[:, 1:], torch.zeros_like(plan[:, :1])], 1)       # the rest of the plan starts the next one
        for k, e in enumerate(live):
            for act in raw_actions(plan[k, 0].float().cpu().numpy()):
                obs, _, _, info = envs[e].step(act)
            img[e], state[e] = obs["visual"], info["state"]
            path[e].append(np.round(state[e][:5], 2).tolist())
            if envs[e].eval_state(tasks[e]["goal"], state[e])["success"]:
                done[e], steps[e] = True, (p + 1) * SKIP
    out = []
    for e, t in enumerate(tasks):
        g, s = t["goal"], state[e]
        moved = float(np.linalg.norm(g[2:4] - t["start"][2:4]))
        turned = float(abs((g[4] - t["start"][4] + np.pi) % (2 * np.pi) - np.pi))
        out.append(dict(episode=t["episode"], t=t["t"], success=bool(done[e]), env_steps=int(steps[e]), goal=np.round(g[:5], 2).tolist(),
                        block_must_move_px=moved, block_must_turn_rad=turned,
                        start_is_success=bool(envs[e].eval_state(g, t["start"])["success"]),
                        final_agent_px=float(np.linalg.norm(g[:2] - s[:2])), final_block_px=float(np.linalg.norm(g[2:4] - s[2:4])),
                        final_angle_rad=float(abs((g[4] - s[4] + np.pi) % (2 * np.pi) - np.pi)), path=path[e]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cost", required=True, choices=("geometry", "content", "both", "head"))
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--goal", type=int, default=GOAL, help="env steps from start to goal")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--elites", type=int, default=30)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.75)            # 12 of 16 GB: stop with an error, never crowd the PC
    model = Head(a.model) if a.cost == "head" else Joint(a.model, a.cost, a.w)
    envs = [make_env() for _ in range(a.n)]
    name = a.name or f"{Path(a.model).stem}_{a.cost}" + (f"_w{a.w:g}" if a.cost == "both" else "")
    rs = ROOT / "results/pusht/planning"
    rs.mkdir(parents=True, exist_ok=True)
    out, f = dict(args=vars(a), seeds={}), rs / f"{name}.json"
    if f.exists():                                              # go on after a restart: every seed has its own tasks and noise
        old = json.loads(f.read_text())
        same = [k for k in vars(a) if k not in ("seeds", "name")]
        if any(old["args"].get(k, GOAL if k == "goal" else None) != vars(a)[k] for k in same):
            raise SystemExit(f"error: {f.name} was made with other settings; use another --name")
        out["seeds"] = old["seeds"]
    for s in a.seeds:
        if str(s) in out["seeds"]:
            print(f"{name} seed {s}: already done, success {np.mean([q['success'] for q in out['seeds'][str(s)]]):.2f}", flush=True)
            continue
        t0 = time.time()
        r = run_seed(model, s, a, envs)
        out["seeds"][str(s)] = r
        hard = [q["success"] for q in r if not q["start_is_success"]]
        push = [q["success"] for q in r if q["block_must_move_px"] > 20 or q["block_must_turn_rad"] > np.pi / 9]
        print(f"{name} seed {s}: success {np.mean([q['success'] for q in r]):.2f}  start-not-already-solved {np.mean(hard):.2f} (n {len(hard)})  "
              f"block must move {np.mean(push):.2f} (n {len(push)})  {(time.time() - t0) / 60:.1f} min", flush=True)
        (rs / f"{name}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
