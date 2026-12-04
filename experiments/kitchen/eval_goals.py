"""Kitchen goal test: start where a held-out demonstration started, reach what its goal IMAGE shows (3 Dec 2026).

Tasks, one of each kind per held-out demonstration (never used for the map or the steering):
  full   goal = its last image, usually 4 objects changed
  first  goal = the image 5 steps after its first object was done
Objects to change = done in the goal and not at the start, by the simulator's own test. The agent sees only images and its
9 joint positions. Success = every object to change has been done at some moment (the benchmark's convention); 'share' =
the average share of them; 'together' = all of them done at the same moment.
Agents (--agent)
  flat    steering aims at the goal image itself
  oracle  steering aims at the held-out demonstration's OWN image --ahead steps later than the closest one so far (ceiling,
          not a method: it is told the route)
  okey    ceiling for System 2: the held-out demonstration's OWN image 5 steps after the next object it changed; when an
          object counts as done is told by the simulator
  chg_skill, chg_img  System 2 with changes that can be combined (change_plan.py, --map labels_ho ...): the next change is
          carried out by the skill steering, or by the image steering aimed at a remembered image
  aif     System 2 as active inference over the same changes (system2/aif_changes.py), carried out by the skill steering;
          --wm: the level-1 world model it dreams in, --aif: settings, e.g. w=0 (no dream)
  v1, pg_* the maze's System 2 (v1, and v2 = the place graph) unchanged
  slow    System 2: a graph of slow states from the training demonstrations picks a remembered image (kitchen_map.py)
python experiments/kitchen/eval_goals.py --agent flat --steer far [--split dev --budget 400]
-> results/kitchen/goals/eval/<agent>_<steer>..._<split>.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mujoco
import numpy as np
import torch

from experiments.kitchen.dino_latents import Encoder
from experiments.kitchen.kitchen_world import ROOT, TASKS, Kitchen, done_tasks
from experiments.kitchen.steer import CHUNK, load_data, load_steer
from system2.safe_runtime import apply_limits


class Bodies:
    """n kitchens in one simulator: the full physics state of each is stored and put back."""

    def __init__(self, starts):
        self.W = Kitchen(); self.m, self.d, self.r = self.W.u.robot_env.model, self.W.u.robot_env.data, self.W.u.robot_env
        self.sig = mujoco.mjtState.mjSTATE_INTEGRATION; self.size = mujoco.mj_stateSize(self.m, self.sig)
        self.st = []; self.obs = []
        for o in starts:
            mujoco.mj_resetData(self.m, self.d); self.obs.append(self.W.set(o)); self.st.append(self._get())

    def _get(self):
        s = np.empty(self.size); mujoco.mj_getState(self.m, self.d, s, self.sig); return s, self.r._last_robot_qpos.copy()

    def _put(self, k):
        s, q = self.st[k]; mujoco.mj_setState(self.m, self.d, s, self.sig); self.r._last_robot_qpos = q.copy()

    def frame(self, k):
        self._put(k); mujoco.mj_forward(self.m, self.d); return self.W.frame().copy()

    def act(self, k, acts):
        self._put(k); out = [self.W.step(x) for x in acts]
        self.obs[k], self.st[k] = out[-1], self._get()
        return np.stack(out)


def make_tasks(M, split, kinds=("full", "first"), cap=60):
    ep, sp = M["ep"], M["split"]; T = []; E = np.flatnonzero(sp == split)
    if split.startswith("new"):                                     # combinations never trained on, same number of tasks from each
        from experiments.kitchen.kitchen_world import combo_split
        c, D, Te = combo_split(M); E = np.flatnonzero(c == split); d = done_tasks(M["obs"]); rng = np.random.default_rng(0); by = {}
        for e in rng.permutation(E):
            r = np.flatnonzero(ep == e); by.setdefault(tuple(k for k in TASKS if d[k][r].any()), []).append(e)
        E = np.sort(np.concatenate([v[: cap // len(by)] for v in by.values()]))
    for e in E:
        r = np.flatnonzero(ep == e); o = M["obs"][r]; d = done_tasks(o); new = {k: int(v.argmax()) for k, v in d.items() if v.any() and not v[0]}
        if not new:
            continue
        for kind in kinds:
            g = len(r) - 1 if kind == "full" else min(len(r) - 1, min(new.values()) + 5)
            need = [k for k in TASKS if d[k][g] and not d[k][0]]
            if need:
                T.append(dict(ep=int(e), kind=kind, start=r[0], goal=r[g], need=need))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="flat")
    ap.add_argument("--steer", default="far")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--holdout", action="store_true", help="slow: build the map without the held-out combinations")
    ap.add_argument("--budget", type=int, default=400, help="env steps (the demonstrations: median 256)")
    ap.add_argument("--ahead", type=int, default=25, help="oracle: env steps ahead")
    ap.add_argument("--kinds", nargs="+", default=["full", "first"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--exec", type=int, default=CHUNK, dest="n_exec", help="env steps acted before looking again (the steering gives 5)")
    ap.add_argument("--map", default="", help="slow: settings of kitchen_map.SlowGraph, e.g. K=96,delta=5")
    ap.add_argument("--wm", default="", help="aif: world model, e.g. vit_ho")
    ap.add_argument("--aif", default="", help="aif: settings of system2/aif_changes.DEFAULT, e.g. w=0,nov=0")
    ap.add_argument("--cap", type=int, default=0, help="only the first n tasks (a try-out; give it a --tag)")
    ap.add_argument("--lookahead", type=int, default=1)
    a = ap.parse_args()
    if a.split.startswith("new"):
        a.kinds = ["full"]
        assert "_ho" in a.steer, "new combinations need a steering trained with --holdout (tag *_ho)"
    name = a.agent + (f"{a.ahead}" if a.agent == "oracle" else "") + (f"_{a.map}" if a.map else "") + (f"_A{a.lookahead}" if a.agent == "slow" or a.agent.startswith("pg_") else "") + f"_{a.steer}" + (f"_x{a.n_exec}" if a.n_exec != CHUNK else "") + f"_{a.split}{a.tag}"; X = a.n_exec
    out = ROOT / "results" / "kitchen" / "goals" / "eval"; out.mkdir(parents=True, exist_ok=True); fn = out / f"{name}.json"
    if fn.exists():
        print("done already:", fn); return
    apply_limits(); torch.manual_seed(0); t0 = time.time()
    Z, M = load_data(); Z = np.asarray(Z); tasks = make_tasks(M, a.split, a.kinds); tasks = tasks[:: max(1, len(tasks) // a.cap)][:a.cap] if a.cap else tasks; n = len(tasks)
    E = Encoder(); net = load_steer(a.steer); dv = E.dv
    B = Bodies([M["obs"][k["start"]] for k in tasks])
    zg = E(np.stack([render_goal(B, M["obs"][k["goal"]]) for k in tasks])).cpu().numpy()      # the goal as the robot would see it
    agents = None
    if a.agent in ("slow", "v1") or a.agent.startswith("pg_"):
        from experiments.kitchen.kitchen_map import build_map
        if a.holdout:
            from experiments.kitchen.kitchen_world import combo_split
            M = dict(M, split=np.where(combo_split(M)[0] == "base", M["split"], "held"))
        mp = build_map(a.agent, a.map, Z, M, lookahead=a.lookahead)
        agents = [mp.new_agent() for _ in tasks]
    keys = []                                                       # okey: (row of the image 5 steps after the object was done, object)
    for k in tasks:
        d = done_tasks(M["obs"][k["start"]:k["goal"] + 1]); keys.append(sorted((k["start"] + int(d[x].argmax()) + 5, x) for x in k["need"]))
    if a.agent.startswith("chg_"):
        from experiments.kitchen.change_plan import ChangePlan
        assert not a.split.startswith("new") or "_ho" in a.map, "new combinations need --map ..._ho"
        mp = ChangePlan(a.map, Z); agents = [mp.new_agent() for _ in tasks]
    if a.agent == "aif":
        from experiments.kitchen.kitchen_world import combo_split
        from experiments.kitchen.world_model import load_wm
        from system2.aif_changes import AIFPlan
        assert "_ho" in a.map and (not a.wm or "_ho" in a.wm), "aif: networks trained without the held-out combinations"
        rows = np.flatnonzero((M["split"][M["ep"]] == "train") & (combo_split(M)[0][M["ep"]] == "base"))
        mp = AIFPlan(a.map, Z, M, rows, wm=load_wm(a.wm) if a.wm else None, cfg=a.aif); agents = [mp.new_agent() for _ in tasks]
        print("A: seen when done", mp.hit.round(3), "seen when not done", mp.false.round(3), flush=True)
    ever = [dict() for _ in tasks]; together = np.full(n, -1); stop = np.full(n, -1); ptr = np.zeros(n, int); why = [dict() for _ in tasks]
    P = [[B.obs[k]] for k in range(n)]
    for it in range(a.budget // X):
        live = [k for k in range(n) if stop[k] < 0]
        if not live:
            break
        z = E(np.stack([B.frame(k) for k in live])).cpu().numpy(); tgt = zg[live].copy()
        for b, k in enumerate(live):
            if a.agent == "oracle":
                r = np.arange(tasks[k]["start"], tasks[k]["goal"] + 1); w = r[ptr[k]: ptr[k] + 2 * a.ahead]        # closest of the next frames, never back
                ptr[k] += int(((Z[w] - z[b]) ** 2).sum(1).argmin()); tgt[b] = Z[r[min(len(r) - 1, ptr[k] + a.ahead)]]
            elif a.agent == "okey":
                left = [x for x in keys[k] if x[1] not in ever[k]]
                if left:
                    tgt[b] = Z[min(tasks[k]["goal"], left[0][0])]
            elif agents is not None:
                i, reason = agents[k].target(z[b], zg[k], *([B.obs[k][:9]] if a.agent == "aif" else []))
                why[k][reason] = why[k].get(reason, 0) + 1
                if i is not None:
                    tgt[b] = Z[i]
        q = np.stack([B.obs[k][:9] for k in live])
        with torch.no_grad():
            A = net(*(torch.as_tensor(x, device=dv).float() for x in (z, q, tgt))).cpu().numpy()
        if a.agent in ("chg_skill", "aif"):
            j = [b for b, k in enumerate(live) if agents[k].k is not None]
            if j:
                with torch.no_grad():
                    A[j] = mp.S(torch.as_tensor(z[j], device=dv).float(), torch.as_tensor(q[j], device=dv).float(), torch.as_tensor([agents[live[b]].k for b in j], device=dv)).cpu().numpy()
        for b, k in enumerate(live):
            s = B.act(k, A[b][:X]); P[k].append(s[-1]); d = done_tasks(s); need = tasks[k]["need"]
            for x in TASKS:
                if d[x].any() and x not in ever[k]:
                    ever[k][x] = it * X + int(d[x].argmax()) + 1
            al = np.all([d[x] for x in need], 0)
            if al.any() and together[k] < 0:
                together[k] = it * X + int(al.argmax()) + 1
            if all(x in ever[k] for x in need):
                stop[k] = (it + 1) * X
        if (it + 1) % (50 // X) == 0:
            print(f"step {(it + 1) * X}/{a.budget}: all done in {(stop >= 0).mean():.2f} of the tasks  {time.time() - t0:.0f}s", flush=True)
    start_done = [done_tasks(M["obs"][k["start"]]) for k in tasks]
    R = dict(agent=a.agent, args=vars(a), n=n, wall_s=round(time.time() - t0), kinds={})
    for kind in a.kinds:
        I = [k for k in range(n) if tasks[k]["kind"] == kind]
        sh = [np.mean([x in ever[k] for x in tasks[k]["need"]]) for k in I]
        wrong = [sum(x not in tasks[k]["need"] and not start_done[k][x] for x in ever[k]) for k in I]
        R["kinds"][kind] = dict(n=len(I), success=round(float(np.mean([stop[k] >= 0 for k in I])), 3), share=round(float(np.mean(sh)), 3), share_se=round(float(np.std(sh) / np.sqrt(len(sh))), 3),
                                done_per_task=round(float(np.mean([sum(x in ever[k] for x in tasks[k]["need"]) for k in I])), 2), needed=round(float(np.mean([len(tasks[k]["need"]) for k in I])), 2),
                                together=round(float(np.mean([together[k] >= 0 for k in I])), 3), wrong_objects=round(float(np.mean(wrong)), 2),
                                median_steps=float(np.median([stop[k] for k in I if stop[k] >= 0])) if any(stop[k] >= 0 for k in I) else None)
        print(f"RESULT {name} {kind}: {R['kinds'][kind]}", flush=True)
    R["tasks"] = [dict(ep=k["ep"], kind=k["kind"], need=k["need"], done=ever[i], stop=int(stop[i]), why=why[i], ptr=int(ptr[i]), states=agents[i].trace if agents else None, choices=getattr(agents[i], "log", None) if agents else None, demo_len=int(k["goal"] - k["start"])) for i, k in enumerate(tasks)]
    fn.write_text(json.dumps(R, indent=1))
    (out / "traj").mkdir(exist_ok=True); np.savez_compressed(out / "traj" / f"{name}.npz", **{f"{i}": np.stack(p) for i, p in enumerate(P)})


def render_goal(B, obs):
    B.W.set(obs); return B.W.frame().copy()


if __name__ == "__main__":
    main()
