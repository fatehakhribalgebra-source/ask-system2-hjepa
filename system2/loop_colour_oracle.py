"""The colour game with priors and oracle labels (run sheet T5b, protocol 5b). No world model yet.

    where = the arm from xy      what = the true ball colour while the torso is within 2 m of that ball, plus the
                                        outcome (food = correct, grey ring = wrong)
    why   = system2/rule_memory.py (81 rules, evidence, commit at 16 nats; before commit: information gain)
    how   = the expert: "look at ball b" = walk until within 2 m of it; "choose ball b" = walk to it and stay until the
            env reports the outcome (within 1.0 m for 2 L1 steps). Trial ends at the outcome or 600 env steps.

    python tools/capped.py -- python system2/loop_colour_oracle.py --out docs/notes/t5b_results.json

60 trials per run, new random colours each trial, `outcome='rule'` (true rule: centre ball red -> left,
green -> centre, blue -> right), empty event list at the start. Agents: `prior` (rule memory), `noprior`
(pure counting over (ball, own colour) pairs, always looks at all balls).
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

from envs.tmaze.expert import Expert, walk_to  # noqa: E402
from envs.tmaze.tmaze_env import ARMS, COLOURS, JUNCTION_IJ, ball_xy, ij_to_xy, make_tmaze_env  # noqa: E402

ARM_CELLS = {"left": {(4, 1), (4, 2)}, "centre": {(5, 3), (6, 3)}, "right": {(4, 4), (4, 5)}}
from system2.rule_memory import CORRECT, WRONG, PairCounter, RuleMemory, true_rule_index  # noqa: E402

TRIAL_STEPS = 600
SEE_DIST = 2.0
AGENTS = {"prior": RuleMemory, "noprior": PairCounter}


def path_len(env, ball):
    """Walking distance from the torso to a ball: straight if already in that ball's arm, else via the junction."""
    xy = env.get_xy()
    goal = ball_xy(ARMS[ball])
    jx = np.array(ij_to_xy(JUNCTION_IJ))
    if env.xy_to_ij(xy) in ARM_CELLS[ARMS[ball]]:
        return float(np.linalg.norm(goal - xy))
    return float(np.linalg.norm(jx - xy) + np.linalg.norm(goal - jx))


def run_trial(env, expert, agent, colours, seed, rng):
    env.reset(seed=seed, options=dict(game="colour", ball_colours=tuple(COLOURS[c] for c in colours), outcome="rule"))
    expert.set_seed(seed)
    known, looks, steps, info = {}, [], 0, {}
    committed_at_start = agent.committed is not None
    outcome, chosen, flipped, intended, unintended = -1, None, False, None, False
    while steps < TRIAL_STEPS:
        kind, b = agent.next_action(known, rng, cost=[path_len(env, k) for k in range(3)])
        if kind == "look":
            r = walk_to(env, expert, goal_xy=ball_xy(ARMS[b]), max_steps=TRIAL_STEPS - steps, arrive_dist=SEE_DIST)
            steps += r["steps"]
            if r["flipped"]:
                flipped = True
                break
            if r["terminated"]:                       # lingered within 1 m of a ball for 2 L1 steps while looking:
                info = r["info"]                      # the env counts that as a choice (an unintended one)
                if info.get("outcome", -1) >= 0:
                    outcome, chosen = int(info["outcome"]), int(info["chosen_ball"])
                    if chosen not in known and np.linalg.norm(env.get_xy() - ball_xy(ARMS[chosen])) < SEE_DIST:
                        known[chosen] = int(colours[chosen])
                unintended = True
                break
            if np.linalg.norm(env.get_xy() - ball_xy(ARMS[b])) < SEE_DIST:
                known[b] = int(colours[b])          # what = the true colour, seen within 2 m
                looks.append(b)
            continue
        intended = b                                  # choose: walk to the ball and stay until the outcome
        goal = ball_xy(ARMS[b])
        r = walk_to(env, expert, goal_xy=goal, max_steps=TRIAL_STEPS - steps)
        steps += r["steps"]
        info, terminated = r["info"], r["terminated"]
        flipped = r["flipped"]
        while not terminated and not flipped and steps < TRIAL_STEPS:
            _, _, terminated, _, info = env.step(expert.act(env, goal))
            steps += 1
            flipped = env.data.qpos[2] < 0.3
        if info and info.get("outcome", -1) >= 0:
            outcome, chosen = int(info["outcome"]), int(info["chosen_ball"])
        break
    if outcome >= 0 and (chosen in known or not isinstance(agent, PairCounter)):
        agent.add(known, chosen, CORRECT if outcome == 1 else WRONG)   # the rule memory marginalises unseen colours
    return dict(colours=[int(c) for c in colours], looks=looks, looked_centre=1 in looks, n_looks=len(looks),
                intended=intended, chosen=chosen, outcome=outcome, correct=outcome == 1, flipped=bool(flipped),
                unintended_choice=unintended,
                steps=steps, committed_before=committed_at_start,
                committed=None if agent.committed is None else int(agent.committed),
                log_odds=round(agent.occam()[1], 3) if hasattr(agent, "occam") else None)


def run(agent_name, seed, n_trials):
    rng = np.random.default_rng([seed, 77])
    agent = AGENTS[agent_name]()
    env = make_tmaze_env(size=64)
    env.reset(seed=0)
    expert = Expert(env, sigma=0.2, seed=seed)
    rows = []
    for t in range(n_trials):
        colours = rng.integers(3, size=3)
        row = run_trial(env, expert, agent, colours, seed=seed * 1000 + t, rng=rng)
        row["trial"] = t
        rows.append(row)
    env.close()
    return rows


def summarise(rows):
    acc = np.array([r["correct"] for r in rows], float)
    out = dict(accuracy=round(float(acc.mean()), 3), last20=round(float(acc[-20:].mean()), 3),
               no_outcome=int(sum(r["outcome"] < 0 for r in rows)), flipped=int(sum(r["flipped"] for r in rows)),
               unintended_choices=int(sum(r["unintended_choice"] for r in rows)))
    ct = next((r["trial"] for r in rows if r["committed"] is not None), None)
    if ct is not None:
        pre = [r for r in rows if not r["committed_before"]]
        post = [r for r in rows if r["committed_before"]]
        out.update(commit_trial=ct, committed_rule_true=rows[-1]["committed"] == true_rule_index(),
                   acc_before_commit=round(float(np.mean([r["correct"] for r in pre])), 3) if pre else None,
                   acc_after_commit=round(float(np.mean([r["correct"] for r in post])), 3) if post else None,
                   looks_before=round(float(np.mean([r["n_looks"] for r in pre])), 2) if pre else None,
                   looks_after=round(float(np.mean([r["n_looks"] for r in post])), 2) if post else None,
                   centre_looked_before=round(float(np.mean([r["looked_centre"] for r in pre])), 2) if pre else None,
                   centre_looked_after=round(float(np.mean([r["looked_centre"] for r in post])), 2) if post else None)
    else:
        out.update(commit_trial=None, centre_looked=round(float(np.mean([r["looked_centre"] for r in rows])), 2),
                   looks=round(float(np.mean([r["n_looks"] for r in rows])), 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", default="prior,noprior")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--out", default=None)
    ap.add_argument("--one", default=None, help="internal: agent:seed")
    a = ap.parse_args()
    if a.one:
        name, seed = a.one.split(":")
        print("RESULT " + json.dumps(run(name, int(seed), a.trials)), flush=True)
        return
    jobs = [(g, int(s)) for g in a.agents.split(",") for s in a.seeds.split(",")]
    env = dict(os.environ, OMP_NUM_THREADS="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    procs = [(g, s, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one", f"{g}:{s}", "--trials",
                                      str(a.trials)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     env=env)) for g, s in jobs]
    results = {}
    for g, s, p in procs:
        out, err = p.communicate()
        line = next((l for l in out.splitlines() if l.startswith("RESULT ")), None)
        if line is None:
            sys.exit(f"worker {g}:{s} failed:\n{err[-3000:]}")
        results.setdefault(g, {})[s] = json.loads(line[7:])
        print(f"{g} seed {s}: {json.dumps(summarise(results[g][s]))}", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(summary={g: {s: summarise(v) for s, v in d.items()} for g, d in results.items()},
                           trials=results), f, indent=1)


if __name__ == "__main__":
    main()
