"""Picture of dream_maps.py: the first three unseen random mazes (not chosen). -> results/pointmaze_ts/dreams/dreams.png"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

O = Path(__file__).resolve().parents[2] / "results" / "pointmaze_ts" / "dreams"; D = np.load(O / "dream_maps.npz"); W = D["walls"]
cm = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#86b6ef", "#2a78d6", "#0d366b"]); ink, mute = "#0b0b0b", "#52514e"
fig, ax = plt.subplots(3, 3, figsize=(8.6, 9.4), facecolor="#fcfcfb")
for r in range(3):
    s = D["starts"][r, 0]
    for c, (t, P) in enumerate((("True maze", W[r].astype(float)), ("Dreamt standing next to each spot", 1 - D["many_local"][r]), ("Dreamt from one picture", 1 - D["many_chain"][2 * r]))):
        a = ax[r, c]; im = a.imshow(P[1:7, 1:7], cmap=cm, vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
        for k in range(7):
            a.axhline(k - .5, color="#fcfcfb", lw=2); a.axvline(k - .5, color="#fcfcfb", lw=2)
        for v in a.spines.values():
            v.set_visible(False)
        wrong = (P[1:7, 1:7] > .5) != W[r, 1:7, 1:7]
        if c == 2:
            wrong[s[0] - 1, s[1] - 1] = False; a.text(s[1] - 1, s[0] - 1, "start", ha="center", va="center", fontsize=8, color=ink, bbox=dict(fc="#fcfcfb", ec="none", pad=1))
        for y, x in np.argwhere(wrong):
            a.text(x, y, "×", ha="center", va="center", fontsize=17, color="#fcfcfb" if P[y + 1, x + 1] > .55 else "#b3261e", fontweight="bold")
        if r == 0:
            a.set_title(t, fontsize=10.5, color=ink, pad=8)
        a.set_xlabel("" if c == 0 else f"{int(wrong.sum())} of {36 - (c == 2)} wrong", fontsize=9.5, color=mute)
fig.subplots_adjust(left=.03, right=.97, top=.94, bottom=.12, wspace=.08, hspace=.16)
b = fig.colorbar(im, cax=fig.add_axes([.3, .055, .4, .016]), orientation="horizontal"); b.outline.set_visible(False); b.set_ticks([0, .5, 1]); b.set_ticklabels(["sure it is open", "no idea", "sure it is a wall"]); b.ax.tick_params(labelsize=9, colors=mute, length=0)
fig.text(.5, .015, "× = the dream's more likely answer is wrong", ha="center", fontsize=9, color=mute); fig.savefig(O / "dreams.png", dpi=130, facecolor=fig.get_facecolor())
