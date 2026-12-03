"""Table of the kitchen goal test (results/kitchen/goals/eval/*.json), full goals split into combinations the steering was and was
not trained on. python experiments/kitchen/summarize_goals.py -> results/kitchen/goals/summary.md"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

from experiments.kitchen.kitchen_world import ROOT, combo_split

M = dict(np.load(ROOT / "data" / "kitchen" / "dino224" / "meta.npz")); tag = combo_split(M)[0]; o = ROOT / "results" / "kitchen" / "goals"
rows = ["| agent | steering | goals | tasks | whole goal | objects done | wrong objects per task | steps |", "|---|---|---|---|---|---|---|---|"]
for f in sorted((o / "eval").glob("*.json")):
    R = json.loads(f.read_text()); a = R["args"]; ho = "_ho" in a["steer"]
    groups = {}
    for t in R["tasks"]:
        if t["kind"] == "full":
            g = "known combinations" if not ho or tag[t["ep"]] == "base" else {"newdev": "NEW combinations (dev)", "newtest": "new combinations (test sets, not used)"}[tag[t["ep"]]]
        else:
            g = "one object"
        groups.setdefault(g, []).append(t)
    for g, T in groups.items():
        if "not used" in g:
            continue                                                # the 4 test sets stay untouched until the design is frozen
        S = [t["stop"] for t in T if t["stop"] >= 0]; sh = [np.mean([x in t["done"] for x in t["need"]]) for t in T]; w = [sum(x not in t["need"] for x in t["done"]) for t in T]
        name = a["agent"] + (f" {a['map']} A{a['lookahead']}" if a["agent"] == "slow" else f" A{a['lookahead']}" if a["agent"].startswith("pg_") else f" {a['map']}" if a["agent"].startswith("chg_") else "")
        rows.append(f"| {name} | {a['steer']} | {g} | {len(T)} | {100 * len(S) / len(T):.0f}% | {100 * np.mean(sh):.0f}% | {np.mean(w):.2f} | {np.median(S) if S else '–'} |")
(o / "summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8"); print("\n".join(rows))
