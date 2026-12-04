"""Video of one typical life of the adaptive System 2 in the closed corridor (from adaptive_record.pkl)."""
import pickle, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as iio
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle
H = Path(__file__).resolve().parent
D = pickle.load(open(H / "adaptive_record.pkl", "rb")); R = D["R"]
n = np.array([sum(t["ok"] for t in l) for l in R["learned"]]); L = int(np.where(n == int(np.median(n)))[0][0])
AG = [("fixed", "Ours: S2 map, not adaptive"), ("counts", "Ours: S2 map + counting failures"), ("learned", "Ours: adaptive S2 (trust rule)")]
print("life", L, {a: "".join("S" if t["ok"] else "." for t in R[a][L]) for a, _ in AG}, {a: [t["steps"] for t in R[a][L]] for a, _ in AG})
vw = iio.get_writer(H / "adaptive_s2_closed_corridor.mp4", fps=15, codec="libx264", quality=7, macro_block_size=2)
for k in range(10):
    T = [R[a][L][k] for a, _ in AG]; assert all(np.allclose(t["goal"], T[0]["goal"]) and np.allclose(t["path"][0], T[0]["path"][0]) for t in T)
    fig, axs = plt.subplots(1, 3, figsize=(14.4, 5.6), dpi=100); art = []
    for ax, t in zip(axs, T):
        for x, y in np.argwhere(D["closed"]):
            new = not D["orig"][x, y]
            ax.add_patch(Rectangle((x - 0.7, y - 0.7), 1, 1, color="#8a5a5a" if new else "#3d4451", lw=0, zorder=1))
        ax.set_xlim(-0.7, 7.3); ax.set_ylim(-0.7, 7.3); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        lc = LineCollection(D["seg"], cmap="RdYlGn", clim=(0, 1), lw=0.9, alpha=0.8, zorder=2); ax.add_collection(lc)
        ax.add_patch(Circle(t["goal"], 0.5, fill=False, ec="#2e9e5b", lw=1.5, ls="--", zorder=4)); ax.plot(*t["goal"], "*", ms=15, color="#2e9e5b", zorder=4)
        ax.plot(*t["path"][0], "s", ms=7, color="#123f85", mfc="none", zorder=4)
        p, = ax.plot([], [], "-", color="#2a6fdb", lw=2, zorder=5); x, = ax.plot([], [], "X", color="#e07b1a", ms=10, zorder=6); b, = ax.plot([], [], "o", color="#123f85", ms=10, zorder=7)
        art.append((lc, p, x, b, ax.set_title("x\nx", fontsize=12)))
    fig.text(0.5, 0.02, "Lines: the map's connections through the closed corridor (red block), green = trusted, red = not trusted.   X: next target.\n"
             "Logic test: the agent is told its position and uses a simple controller.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93)); end = max(t["steps"] for t in T)
    for s in list(range(end + 1)) + [end] * 12:
        for (a, lab), t, (lc, p, x, b, ti) in zip(AG, T, art):
            i = min(s, t["steps"]); j = min(i, t["steps"] - 1); q = t["path"][:5 * i + 1]
            lc.set_array(t["bel"][j]); p.set_data(q[:, 0], q[:, 1]); x.set_data(t["target"][j][:1], t["target"][j][1:]); b.set_data(q[-1:, 0], q[-1:, 1])
            done = s >= t["steps"]; before = sum(u["ok"] for u in R[a][L][:k]) + (done and t["ok"])
            ti.set_text(f"{lab}\ntask {k + 1} of 10, step {i}: {('reached the goal' if t['ok'] else 'out of time') if done else 'running'}   (solved {before})")
        fig.canvas.draw(); vw.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    if k in (0, 9): fig.savefig(H / f"chk{k}.png")
    plt.close(fig)
vw.close()

