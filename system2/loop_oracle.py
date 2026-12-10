"""The System 2 T-maze loop with oracle labels (run sheet T5, protocol 5.5). No world model yet: the env's true state
stands in for the learned labels and the walking expert stands in for the planner.

    where = maze cell (i, j) from xy (as its centre)      what = the cue while it is in view, eating -> food, else walk
    why   = event memory -> p* = argmin_p G(p) over the arm ends (left, right)
    how   = the expert walks to p*; decide again every L1 step (5 env steps); trial ends at eating or 600 env steps

    python tools/capped.py -- python system2/loop_oracle.py --out docs/notes/t5_results.json

Conditions (each over --seeds; a seed sets the cue order, env seeds and expert noise; memory starts empty):
det_hard_eta0, det_hard_eta1, det_soft_eta1, det_random (deterministic rule red -> left, amber -> right), and
p80_hard_eta0, p80_hard_eta1 (the food follows the rule in 80 % of trials, else it is in the other arm).
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402

from envs.tmaze.expert import FLIP_Z, Expert  # noqa: E402
from envs.tmaze.tmaze_env import ARM_END_IJ, CUE_AHEAD, JUNCTION_IJ, START_IJ, ij_to_xy, make_tmaze_env  # noqa: E402
from system2.event_memory import EventMemory, TrialBuilder, gaussian_kernel, hard_kernel  # noqa: E402

L1 = 5                       # env steps per L1 step
TRIAL_STEPS = 600
CUE_VIEW = 3.0               # the cue counts as in view while the torso is within this of it
RULE = {"red": "left", "amber": "right"}
OTHER = {"left": "right", "right": "left"}
CANDIDATES = ["left", "right"]
ARM_CELLS = {"left": {(4, 1), (4, 2)}, "right": {(4, 4), (4, 5)}, "centre": {(5, 3), (6, 3)}}
# what labels as vectors (colours), so that soft kernels have something to measure
WHAT = {"walk": np.zeros(3), "food": np.ones(3), "cue_red": np.array([.9, .1, .1]), "cue_amber": np.array([1., .65, 0.])}
CUE_KEYS = ("cue_red", "cue_amber")
CONDITIONS = {
    "det_hard_eta0": dict(rule_p=1.0, kernels="hard", eta=0.0),
    "det_hard_eta1": dict(rule_p=1.0, kernels="hard", eta=1.0),
    "det_soft_eta1": dict(rule_p=1.0, kernels="soft", eta=1.0),
    "det_hard_eta8": dict(rule_p=1.0, kernels="hard", eta=8.0),
    "det_random": dict(rule_p=1.0, kernels="hard", eta=0.0, random=True),
    "p80_hard_eta0": dict(rule_p=0.8, kernels="hard", eta=0.0),
    "p80_hard_eta1": dict(rule_p=0.8, kernels="hard", eta=1.0),
}
SIGMA_SV, SIGMA_SIG = 1.0, 0.2   # soft kernels: metres (cells are 4 m apart); colour units


def is_cue(w):
    return any(np.array_equal(w, WHAT[k]) for k in CUE_KEYS)


def is_food(w):
    return np.array_equal(w, WHAT["food"])


def arm_of(cell):
    for arm, cells in ARM_CELLS.items():
        if tuple(cell) in cells:
            return arm
    return None


def run_trial(env, expert, mem, cue, food_arm, seed, cfg, tie_order, rng, C=1.0):
    env.reset(seed=seed, options=dict(game="tmaze", cue=cue, food_arm=food_arm))
    expert.set_seed(seed)
    cue_xy = np.array(ij_to_xy(START_IJ)) + [0.0, CUE_AHEAD]
    cand_xy = [np.array(ij_to_xy(ARM_END_IJ[a])) for a in CANDIDATES]
    tb = TrialBuilder(is_cue=is_cue, is_food=is_food)
    random_pick = int(rng.integers(len(CANDIDATES))) if cfg.get("random") else None
    steps, ate, flipped, choices, info = 0, False, False, [], {}
    eating = False
    while steps < TRIAL_STEPS and not ate and not flipped:
        xy = env.get_xy()
        cell = env.xy_to_ij(xy)
        where = np.array(ij_to_xy(cell))
        if eating:
            what = WHAT["food"]
        elif np.linalg.norm(xy - cue_xy) < CUE_VIEW:
            what = WHAT[f"cue_{cue}"]
        else:
            what = WHAT["walk"]
        tb.update(where, what)
        # why: choose p* (re-decided every L1 step; memory only changes between trials)
        if tb.cue is None:
            goal, k = np.array(ij_to_xy(JUNCTION_IJ)), -1
        else:
            k = random_pick if random_pick is not None else mem.choose(tb.cue, cand_xy, C=C, eta=cfg["eta"],
                                                                       tie_order=tie_order)
            goal = cand_xy[k]
        choices.append(k)
        # how: one L1 step of the expert toward p*
        for _ in range(L1):
            _, _, terminated, _, info = env.step(expert.act(env, goal))
            steps += 1
            eating = eating or bool(info["eating"])
            if env.data.qpos[2] < FLIP_Z:
                flipped = True
            if terminated:
                ate = True
            if terminated or flipped:
                break
    if ate:                                       # the last L1 step(s) of eating: feed them to the debounce
        for _ in range(2):
            tb.update(np.array(ij_to_xy(env.xy_to_ij(env.get_xy()))), WHAT["food"])
    rec = tb.record(0)
    seen_arms = [arm_of(env.xy_to_ij(s)) for s in rec.seen]
    first_arm = next((a for a in seen_arms if a is not None), None)
    final_choice = CANDIDATES[choices[-1]] if choices and choices[-1] >= 0 else None
    if ate:
        reason = "success"
    elif flipped:
        reason = "flipped"
    elif first_arm is not None and food_arm != "none" and first_arm != food_arm:
        reason = "wrong arm"
    else:
        reason = "planner did not arrive"
    return rec, dict(cue=cue, food_arm=food_arm, rule_arm=RULE[cue], choice=final_choice, first_arm=first_arm,
                     success=ate, reason=reason, steps=steps)


def run_condition(name, seed, n_trials):
    cfg = CONDITIONS[name]
    rng = np.random.default_rng([seed, 55])
    if cfg["kernels"] == "hard":
        mem = EventMemory(hard_kernel, hard_kernel)
    else:
        mem = EventMemory(gaussian_kernel(SIGMA_SV), gaussian_kernel(SIGMA_SIG))
    cues = np.array(["red"] * (n_trials // 2) + ["amber"] * (n_trials - n_trials // 2))
    rng.shuffle(cues)
    env = make_tmaze_env(size=64)
    env.reset(seed=0)
    expert = Expert(env, sigma=0.2, seed=seed)
    rows = []
    for t, cue in enumerate(cues):
        food = RULE[cue] if rng.random() < cfg["rule_p"] else OTHER[RULE[cue]]
        tie = rng.permutation(len(CANDIDATES))
        rec, row = run_trial(env, expert, mem, str(cue), food, seed=seed * 1000 + t, cfg=cfg, tie_order=tie, rng=rng)
        rec.trial = t
        if rec.cue is not None:
            mem.add(rec)
        row["trial"] = t
        rows.append(row)
    env.close()
    return rows


def summarise(rows):
    s = np.array([r["success"] for r in rows], float)
    out = dict(success_rate=round(float(s.mean()), 3), success_first10=round(float(s[:10].mean()), 3),
               success_last10=round(float(s[-10:].mean()), 3),
               reasons={k: sum(r["reason"] == k for r in rows) for k in
                        ("success", "wrong arm", "planner did not arrive", "flipped")})
    for cue in ("red", "amber"):
        cr = [r for r in rows if r["cue"] == cue]
        # judged only on trials that entered an arm (a flip in the stem enters none: not a wrong choice)
        ok = [r["first_arm"] == r["rule_arm"] for r in cr if r["first_arm"] is not None]
        # the 1-based trial (counting this cue's trials that entered an arm) from which the first arm is always right
        k = len(ok)
        while k > 0 and ok[k - 1]:
            k -= 1
        out[f"{cue}_always_correct_from_cue_trial"] = (k + 1) if k < len(ok) else None
        out[f"{cue}_wrong_first_arm"] = int(len(ok) - sum(ok))
        out[f"{cue}_trials"] = len(cr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--out", default=None)
    ap.add_argument("--one", default=None, help="internal: condition:seed")
    ap.add_argument("--append", action="store_true", help="add to the trials already in --out")
    a = ap.parse_args()
    if a.one:                                         # worker: one condition x seed, JSON on stdout
        name, seed = a.one.split(":")
        rows = run_condition(name, int(seed), a.trials)
        print("RESULT " + json.dumps(rows), flush=True)
        return
    jobs = [(c, int(s)) for c in a.conditions.split(",") for s in a.seeds.split(",")]
    env = dict(os.environ, OMP_NUM_THREADS="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    results, pending = {}, list(jobs)
    if a.append and a.out and os.path.exists(a.out):
        with open(a.out) as f:
            results = {c: {int(s): rows for s, rows in v.items()} for c, v in json.load(f)["trials"].items()}
    running = []
    max_par = 8
    while pending or running:
        while pending and len(running) < max_par:
            c, s = pending.pop(0)
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one", f"{c}:{s}", "--trials",
                                  str(a.trials)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                 env=env)
            running.append((c, s, p))
        c, s, p = running.pop(0)
        out, _ = p.communicate()
        line = next(l for l in out.splitlines() if l.startswith("RESULT "))
        results.setdefault(c, {})[s] = json.loads(line[7:])
        print(f"{c} seed {s}: {json.dumps(summarise(results[c][s]))}", flush=True)
    summary = {}
    for c in results:
        per_seed = [summarise(results[c][s]) for s in sorted(results[c])]
        summary[c] = dict(
            config=CONDITIONS[c],
            success_rate_mean=round(float(np.mean([p["success_rate"] for p in per_seed])), 3),
            success_first10_mean=round(float(np.mean([p["success_first10"] for p in per_seed])), 3),
            success_last10_mean=round(float(np.mean([p["success_last10"] for p in per_seed])), 3),
            per_seed=per_seed,
        )
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(summary=summary, trials=results), f, indent=1)
    print(json.dumps({c: {k: v for k, v in summary[c].items() if k != "per_seed"} for c in summary}, indent=1))


if __name__ == "__main__":
    main()
