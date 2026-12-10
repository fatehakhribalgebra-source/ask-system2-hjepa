"""Learning curves and summary table for the T5 oracle loop (reads the JSON written by loop_oracle.py).

    python system2/plot_t5.py docs/notes/t5_results.json docs/notes/img/t5_learning_curve.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from system2.loop_oracle import summarise  # noqa: E402

ORDER = ["det_hard_eta0", "det_hard_eta1", "det_soft_eta1", "det_hard_eta8", "det_random", "p80_hard_eta0",
         "p80_hard_eta1"]


def main(path, png):
    trials = json.load(open(path))["trials"]
    conds = [c for c in ORDER if c in trials]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, group in zip(axes, (lambda c: c.startswith("det"), lambda c: c.startswith("p80"))):
        for c in [c for c in conds if group(c)]:
            runs = [trials[c][s] for s in sorted(trials[c])]
            s = np.array([[r["success"] for r in rows] for rows in runs], float)      # seeds x trials
            wrong = np.array([[r["first_arm"] is not None and r["first_arm"] != r["rule_arm"] for r in rows]
                              for rows in runs], float)
            k = 5                                                                      # moving average window
            ma = np.convolve(s.mean(0), np.ones(k) / k, mode="valid")
            line, = ax.plot(np.arange(k, s.shape[1] + 1), ma, label=f"{c} (success)")
            cw = np.cumsum(wrong.mean(0))
            ax.plot(np.arange(1, s.shape[1] + 1), cw / 10, ls=":", color=line.get_color())
        ax.set_xlabel("trial")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].text(0.02, 0.03, "eta0, eta1 and soft kernels give identical trials\n(curves overlap); random's dotted "
                 "curve runs off the top", transform=axes[0].transAxes, fontsize=7)
    axes[1].text(0.02, 0.03, "eta0 and eta1 identical (curves overlap)", transform=axes[1].transAxes, fontsize=7)
    axes[0].set_title("deterministic rule (red→left, amber→right)")
    axes[1].set_title("80/20 rule")
    axes[0].set_ylabel("success, 5-trial moving average (3 seeds)\ndotted: cumulative wrong first arms / 10")
    fig.suptitle("T5: System 2 event memory with oracle labels, 40 trials, empty memory at start")
    fig.tight_layout()
    os.makedirs(os.path.dirname(png), exist_ok=True)
    fig.savefig(png, dpi=110)
    print("saved", png)

    print("| condition | success (all / first 10 / last 10) | wrong first arm per run (red, amber) | "
          "always right from cue-trial (red; amber), per seed | failures: wrong arm / flipped |")
    print("|---|---|---|---|---|")
    for c in conds:
        per = [summarise(trials[c][s]) for s in sorted(trials[c])]
        m = lambda k: np.mean([p[k] for p in per])
        rf = ", ".join(str(p["red_always_correct_from_cue_trial"]) for p in per)
        af = ", ".join(str(p["amber_always_correct_from_cue_trial"]) for p in per)
        print(f"| {c} | {m('success_rate'):.2f} / {m('success_first10'):.2f} / {m('success_last10'):.2f} | "
              f"{m('red_wrong_first_arm'):.1f}, {m('amber_wrong_first_arm'):.1f} | {rf}; {af} | "
              f"{sum(p['reasons']['wrong arm'] for p in per)} / {sum(p['reasons']['flipped'] for p in per)} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
