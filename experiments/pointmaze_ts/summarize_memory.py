"""Does experience help? Lifelong vs independent memory on the same tasks, same group size (eval_s2.py --memory).
python experiments/pointmaze_ts/summarize_memory.py [--s2 pg_BAC pg_BACD --seeds 42 43 --group 10]
-> results/pointmaze_ts/s2/summary_memory.md

The lifelong run of each seed starts from the memory the previous seed ended with, so the groups form one life.
"""
import argparse
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2] / "results" / "pointmaze_ts" / "s2"
ap = argparse.ArgumentParser()
ap.add_argument("--s2", nargs="+", default=["pg_BAC", "pg_BACD"])
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
ap.add_argument("--group", type=int, default=10)
a = ap.parse_args()

out = ["# Memory: lifelong vs independent (same tasks, same group size)\n"]
for name in a.s2:
    I, L, t_i, t_l, lived = [], [], [], [], []
    for s in a.seeds:
        fs = [D / f"{name}_s{s}_n50_b60_{m}{a.group}.json" for m in ("ind", "life")]
        if not all(f.exists() for f in fs):
            out.append(f"{name} seed {s}: not complete\n"); break
        i, l = (json.loads(f.read_text()) for f in fs)
        assert i["start_goal_dist"] == l["start_goal_dist"], "different tasks"
        I += i["success"]; L += l["success"]; lived += l["lived_before_group"]
        for r, t in ((i, t_i), (l, t_l)):
            t += np.where(np.array(r["success"]), np.array(r["t_success"]), r["budget"]).tolist()
    if not I:
        continue
    I, L, t_i, t_l = map(np.array, (I, L, t_i, t_l))
    out.append(f"## {name}: independent {100 * I.mean():.0f} %, lifelong {100 * L.mean():.0f} % ({len(I)} tasks)\n")
    out.append(f"Won by memory {int((L & ~I).sum())}, lost by memory {int((I & ~L).sum())}; mean steps (fail = budget) "
               f"{t_i.mean():.1f} -> {t_l.mean():.1f}\n")
    out.append("| group | lived moves before | reflex ok / failed before | independent | lifelong |\n|---|---|---|---|---|")
    for g in range(len(I) // a.group):
        sl = slice(g * a.group, (g + 1) * a.group); m = lived[g]
        out.append(f"| {g + 1} | {m['ne']:.0f} | {m['succ']:.0f} / {m['fail']:.0f} | {int(I[sl].sum())}/{a.group} | {int(L[sl].sum())}/{a.group} |")
    out.append("")
txt = "\n".join(out)
(D / "summary_memory.md").write_text(txt, encoding="utf-8")
print(txt)
