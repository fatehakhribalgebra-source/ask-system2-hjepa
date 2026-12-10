"""Plot T5b: accuracy over trials (prior vs no prior) and the best rule's log odds (prior).

    python system2/plot_t5b.py docs/notes/t5b_results.json docs/notes/img/t5b_colour_game.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main(path, png):
    d = json.load(open(path))
    trials, summ = d["trials"], d["summary"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    k = 10
    for agent, colour in (("prior", "tab:blue"), ("noprior", "tab:grey")):
        runs = [trials[agent][s] for s in sorted(trials[agent])]
        acc = np.array([[r["correct"] for r in rows] for rows in runs], float)
        ma = np.convolve(acc.mean(0), np.ones(k) / k, mode="valid")
        a1.plot(np.arange(k, acc.shape[1] + 1), ma, color=colour,
                label=f"{agent}: 81-rule prior + commit" if agent == "prior" else "no prior: counts over (ball, colour)")
    for s, v in summ["prior"].items():
        if v.get("commit_trial") is not None:
            a1.axvline(v["commit_trial"] + 1, color="tab:blue", ls=":", alpha=0.6)
    for s in sorted(trials["prior"]):
        lo = [r["log_odds"] for r in trials["prior"][s]]
        a2.plot(np.arange(1, len(lo) + 1), lo, label=f"seed {s}")
    a2.axhline(16, color="k", ls="--", lw=1)
    a2.text(1, 17, "commit at 16 nats", fontsize=8)
    a1.set_ylim(0, 1.05)
    a1.axhline(1 / 3, color="k", lw=0.8, ls="--")
    a1.text(11, 0.36, "chance 1/3", fontsize=8)
    a1.set_xlabel("trial")
    a1.set_ylabel(f"accuracy, {k}-trial moving average (3 seeds)")
    a1.set_title("colour game, oracle labels (dotted: commit trials)")
    a1.legend(fontsize=8, loc="lower right")
    a2.set_xlabel("trial")
    a2.set_ylabel("log odds of the best rule vs all others (nats)")
    a2.set_title("rule evidence (prior agent)")
    a2.legend(fontsize=8)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(png), exist_ok=True)
    fig.savefig(png, dpi=110)
    print("saved", png)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
