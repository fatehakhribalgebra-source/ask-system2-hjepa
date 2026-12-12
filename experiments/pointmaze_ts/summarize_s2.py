# Copied from experiments/pointmaze_ts/summarize_s2.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Table of System-2 results on PointMaze-medium long-range tasks + the ablation-ladder decision on dev.
python experiments/pointmaze_ts/summarize_s2.py [--seeds 42 43] -> results/pointmaze_ts/s2/summary_dev.md

Ladder rule (design section 14): v1 -> +B -> +A -> +C -> +D -> +regions -> +F, each step kept only if it improves
dev (mean success over the dev seeds; ties broken by mean steps to success, failures counted as the budget)."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results" / "pointmaze_ts" / "s2"
ORDER = ["mpc", "v1", "pg_v1like", "pg_B", "pg_BA", "pg_BAC", "pg_BACD", "pg_BACDR", "pg_BACDRF"]

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
ap.add_argument("--suffix", default="_n50_b60")
ap.add_argument("--memory", default="_ind", help="place graphs: _ind | _life10 | '' (shared, the runs before 3 Dec)")
ap.add_argument("--level", default="", help="'' (lab latent) or _L<level name>")
a = ap.parse_args()

rows, score = [], {}
for name in ORDER:
    rs = [json.loads(p.read_text()) for s in a.seeds if (p := D / f"{name}{a.level}_s{s}{a.suffix}{a.memory if name.startswith('pg_') else ''}.json").exists()]
    if not rs:
        rows.append(f"| {name} | " + " | ".join("-" for _ in a.seeds) + " | | | |"); continue
    per = {r["seed"]: r["success_rate"] for r in rs}
    t = np.concatenate([np.where(np.array(r["success"]), np.array(r["t_success"]), r["budget"]) for r in rs])
    m = float(np.mean(list(per.values())))
    score[name] = (m, -float(t.mean()), len(rs))
    K = rs[0].get("fit", {}).get("K", "")
    rows.append(f"| {name} | " + " | ".join(f"{100 * per[s]:.0f}" if s in per else "-" for s in a.seeds)
                + f" | {100 * m:.1f} | {t.mean():.1f} | {K} |")

kept, decision = None, []
for name in ORDER[2:]:
    if name not in score or score[name][2] < len(a.seeds):
        decision.append(f"{name}: not complete"); continue
    if kept is None:
        kept = name; decision.append(f"{name}: start of ladder ({100 * score[name][0]:.1f})"); continue
    better = score[name][:2] > score[kept][:2]
    decision.append(f"{name}: {100 * score[name][0]:.1f} vs kept {kept} {100 * score[kept][0]:.1f} -> {'KEEP' if better else 'drop'}")
    if better:
        kept = name
hdr = "| System 2 | " + " | ".join(f"seed {s}" for s in a.seeds) + " | mean % | mean steps (fail = budget) | K |\n|---|" + "---|" * (len(a.seeds) + 3)
txt = (f"# Dev, PointMaze-medium long-range (random cells), 50 tasks/seed, 60 model steps{a.level}, memory: {a.memory or 'shared'}\n\n{hdr}\n"
       + "\n".join(rows) + "\n\nLadder (note: rungs are cumulative as queued; a dropped rung means the next rungs "
       "still contain it and must be re-run without it):\n\n" + "\n".join(f"- {d}" for d in decision) + "\n")
(D / f"summary_dev{a.level}{a.memory}.md").write_text(txt)
print(txt)
