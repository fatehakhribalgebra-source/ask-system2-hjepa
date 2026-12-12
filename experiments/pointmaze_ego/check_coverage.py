# Copied from experiments/pointmaze_ego/check_coverage.py @ pointmaze-ego-2026-12-12 1bc6410 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Coverage and object checks for a collected first-person PointMaze dataset (12 Dec 2026).

Reads the shards written by collect.py and reports, from ground truth only:
  places    frames per free cell, cells never visited, distinct cells per episode, occupancy map
  headings  share of (cell, 8 heading bins) pairs with >= 5 frames; heading histogram evenness (entropy / ln 8)
  objects   presence rate per object, presence correlation between objects, where present objects sit (cell counts,
            chi-square of object x region: is "what" readable from "where"?), and how often each one is seen
            (episodes where it is present and in view at least once; frames in view)
  eating    eating-frame share overall and by behaviour; meals per episode
  tour      one scripted drive through every free cell of Large, without getting stuck (the plan's G0 drive)
and writes a frame sheet (sample views per region, each object, the eating scene) if the frames are big enough.

python experiments/pointmaze_ego/check_coverage.py --data data/pointmaze_ego/test300 [--sheet data/pointmaze_ego/view224]
-> results/pointmaze_ego/<name>/coverage.json, coverage.png, sheet.png
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import h5py
import numpy as np

NAMES = ("cue_a", "cue_b", "food")


def load(d):
    keys = ("xy", "yaw", "cell", "visible", "eating", "food_eaten", "mode", "proprio")
    out = {k: [] for k in keys}
    ep = {k: [] for k in ("ep_offset", "ep_len", "ep_present", "ep_mode", "ep_obj_cells")}
    shards, base = sorted(Path(d).glob("w*.h5")), 0
    for s in shards:
        with h5py.File(s, "r") as h:
            n = int(h.attrs["n_frames"])
            for k in keys:
                out[k].append(h[k][:n])
            for k in ep:
                v = h[k][:]
                ep[k].append(v + base if k == "ep_offset" else v)
            base += n
    return {k: np.concatenate(v) for k, v in out.items()}, {k: np.concatenate(v) for k, v in ep.items()}, shards


def chi2_p(table):
    """Pearson chi-square test of independence for a contingency table; returns (chi2, dof, p)."""
    from math import exp, lgamma, log
    t = np.asarray(table, float)
    t = t[t.sum(1) > 0][:, t.sum(0) > 0]
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    x2 = float(((t - e) ** 2 / e).sum())
    k = (t.shape[0] - 1) * (t.shape[1] - 1)
    # upper regularised gamma Q(k/2, x2/2) by series / continued fraction
    a, x = k / 2, x2 / 2
    if x < a + 1:
        s, term, n = 1 / a, 1 / a, 0
        while abs(term) > 1e-12 * abs(s) and n < 1000:
            n += 1
            term *= x / (a + n)
            s += term
        p = 1 - s * exp(-x + a * log(x) - lgamma(a)) if x > 0 else 1.0
    else:
        b, c, dd = x + 1 - a, 1e300, 1 / (x + 1 - a)
        h = dd
        for i in range(1, 1000):
            an = -i * (i - a)
            b += 2
            dd = 1 / (an * dd + b)
            c = b + an / c
            h *= dd * c
        p = exp(-x + a * log(x) - lgamma(a)) * h
    return x2, k, float(p)


def tour(env, cap=4000):
    """drive through every free cell (nearest unvisited next, along the maze path); stuck = < 5 cm in 20 steps."""
    from experiments.pointmaze_ego.collect import steer
    env.reset(seed=0, obj_seed=0, present=[0, 0, 0], start=env.free[0], yaw=0.0)
    seen, hist, stuck, t = {env.cell_of(env.xy())}, [], 0, 0
    while len(seen) < len(env.free) and t < cap:
        here = env.cell_of(env.xy())
        goal = min((c for c in env.free if c not in seen), key=lambda c: env.bfs(here, c))
        while env.cell_of(env.xy()) != goal and t < cap:
            a, _ = steer(env, env.centre(goal))
            env.step(a)
            t += 1
            seen.add(env.cell_of(env.xy()))
            hist.append(env.xy())
            if len(hist) > 20 and np.linalg.norm(hist[-1] - hist[-21]) < 0.05:
                stuck += 1
    return dict(cells_visited=len(seen), cells_total=len(env.free), steps=t, stuck_steps=stuck,
                seconds=round(t * 0.05, 1))


def sheet(d, out, per_row=6):
    from PIL import Image, ImageDraw
    from ask.envs.pointmaze_ego.world import EgoMaze
    env = EgoMaze(size=16)
    shards = sorted(Path(d).glob("w*.h5"))
    rows, rng = [], np.random.default_rng(0)
    picks = {}                                              # label -> (shard, index)
    for si, s in enumerate(shards):
        with h5py.File(s, "r") as h:
            n = int(h.attrs["n_frames"])
            vis, eat, ph, cell = h["visible"][:n], h["eating"][:n], h["eat_phase"][:n], h["cell"][:n].astype(int)
            od = np.linalg.norm(h["obj_xy"][:n] - h["xy"][:n][:, None], axis=-1)
            for i, nm in enumerate(NAMES):
                ok = np.flatnonzero((vis[:, i] > 0) & (od[:, i] < 1.2) & (eat == 0))
                for j, f in enumerate(ok[:: max(1, len(ok) // 3)][:3]):
                    picks.setdefault(f"{nm} {j}", (si, int(f)))
            for q in (0.1, 0.3, 0.5, 0.7, 0.9):
                ok = np.flatnonzero((eat > 0) & (np.abs(ph - q) < 0.04))
                if len(ok):
                    picks.setdefault(f"eating {q:.1f}", (si, int(ok[0])))
            noobj = vis.sum(1) == 0
            for r in range(6):
                ok = np.flatnonzero(noobj & (eat == 0) & np.array([env.region(tuple(c)) == r for c in cell]))
                if len(ok):
                    picks.setdefault(f"region {r}", (si, int(ok[rng.integers(len(ok))])))
    order = [k for k in picks if k.startswith("region")] + [k for k in picks if k[:3] in ("cue", "foo")] + \
            [k for k in picks if k.startswith("eating")]
    ims = []
    for k in order:
        si, f = picks[k]
        with h5py.File(shards[si], "r") as h:
            im = Image.fromarray(h["pixels"][f]).convert("RGB")
        S = im.size[0]
        canvas = Image.new("RGB", (S, S + 16), "white")
        canvas.paste(im, (0, 16))
        ImageDraw.Draw(canvas).text((3, 2), k, fill="black")
        ims.append(canvas)
    if not ims:
        return []
    W, H = ims[0].size
    nr = (len(ims) + per_row - 1) // per_row
    grid = Image.new("RGB", (W * per_row, H * nr), "white")
    for i, im in enumerate(ims):
        grid.paste(im, ((i % per_row) * W, (i // per_row) * H))
    grid.save(out)
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sheet", default=None, help="a dataset with 224 px frames for the view sheet (default --data)")
    ap.add_argument("--no-tour", action="store_true")
    a = ap.parse_args()
    from ask.envs.pointmaze_ego.world import EgoMaze
    d = ROOT / a.data if not Path(a.data).is_absolute() else Path(a.data)
    res_dir = ROOT / "results" / "pointmaze_ego" / d.name
    res_dir.mkdir(parents=True, exist_ok=True)
    F, E, shards = load(d)
    env = EgoMaze(size=16)
    nr, nc = env.wall.shape
    N, NE = len(F["xy"]), len(E["ep_offset"])
    cell = F["cell"].astype(int)
    occ = np.zeros((nr, nc), int)
    np.add.at(occ, (cell[:, 0], cell[:, 1]), 1)
    free_counts = np.array([occ[c] for c in env.free])
    hb = ((F["yaw"] % (2 * np.pi)) / (2 * np.pi) * 8).astype(int) % 8
    ch = np.zeros((nr, nc, 8), int)
    np.add.at(ch, (cell[:, 0], cell[:, 1], hb), 1)
    ch_free = np.array([ch[c] for c in env.free])
    hh = np.bincount(hb, minlength=8) / N
    distinct = [len({tuple(c) for c in cell[o:o + l]}) for o, l in zip(E["ep_offset"], E["ep_len"])]
    pres = E["ep_present"].astype(bool)
    vis = F["visible"] > 0
    obj = {}
    region_tab = np.zeros((3, 6), int)
    cell_tab = np.zeros((3, len(env.free)), int)
    for i, nm in enumerate(NAMES):
        eps = np.flatnonzero(pres[:, i])
        seen_ep, seen_fr, by_mode = [], [], {0: [], 1: []}
        for e in eps:
            o, l = E["ep_offset"][e], E["ep_len"][e]
            v = vis[o:o + l, i]
            seen_ep.append(v.any())
            seen_fr.append(v.mean())
            by_mode[int(E["ep_mode"][e])].append(v.any())
            c = tuple(E["ep_obj_cells"][e, i])
            region_tab[i, env.region(c)] += 1
            cell_tab[i, env._idx[c]] += 1
        obj[nm] = dict(present_rate=round(float(pres[:, i].mean()), 3), episodes_present=int(len(eps)),
                       seen_in_episodes=round(float(np.mean(seen_ep)), 3) if eps.size else None,
                       seen_in_drive_episodes=round(float(np.mean(by_mode[0])), 3) if by_mode[0] else None,
                       seen_in_visit_episodes=round(float(np.mean(by_mode[1])), 3) if by_mode[1] else None,
                       frames_in_view_when_present=round(float(np.mean(seen_fr)), 4) if eps.size else None,
                       distinct_cells=int((cell_tab[i] > 0).sum()))
    x2r, dfr, pr = chi2_p(region_tab)
    x2c, dfc, pc = chi2_p(cell_tab)
    corr = np.corrcoef(pres.T.astype(float))
    meals = [int(F["food_eaten"][o:o + l].sum()) for o, l in zip(E["ep_offset"], E["ep_len"])]
    speed = np.abs(F["proprio"][:, 2])
    out = dict(
        data=str(a.data), shards=len(shards), episodes=int(NE), frames=int(N),
        visit_episodes=int(E["ep_mode"].sum()), drive_episodes=int(NE - E["ep_mode"].sum()),
        places=dict(free_cells=len(env.free), cells_never_visited=int((free_counts == 0).sum()),
                    frames_per_cell_min=int(free_counts.min()), frames_per_cell_median=int(np.median(free_counts)),
                    frames_per_cell_max=int(free_counts.max()),
                    distinct_cells_per_episode_mean=round(float(np.mean(distinct)), 1)),
        headings=dict(cell_heading_pairs_with_5_frames=round(float((ch_free >= 5).mean()), 3),
                      heading_evenness=round(float(-(hh * np.log(hh + 1e-12)).sum() / np.log(8)), 3),
                      heading_share_per_bin=[round(float(x), 3) for x in hh]),
        objects=obj,
        presence_correlation=[[round(float(x), 3) for x in r] for r in corr],
        object_vs_region_chi2=dict(chi2=round(x2r, 2), dof=dfr, p=round(pr, 3)),
        object_vs_cell_chi2=dict(chi2=round(x2c, 2), dof=dfc, p=round(pc, 3),
                                 note="sparse table (few episodes per cell): read with care"),
        any_object_in_view_frames=round(float(vis.any(1).mean()), 3),
        eating=dict(share=round(float(F["eating"].mean()), 4),
                    share_visit=round(float(F["eating"][F["mode"] == 1].mean()), 4) if (F["mode"] == 1).any() else None,
                    share_drive=round(float(F["eating"][F["mode"] == 0].mean()), 4) if (F["mode"] == 0).any() else None,
                    meals_total=int(sum(meals)), episodes_with_food=int(pres[:, 2].sum()),
                    meals_per_food_visit_episode=round(float(np.mean([m for m, p, v in zip(meals, pres[:, 2], E["ep_mode"])
                                                                     if p and v])), 2) if (pres[:, 2] & (E["ep_mode"] == 1)).any() else None),
        near_still_frames_not_eating=round(float(((speed < 0.03) & (F["eating"] == 0)).mean()), 3),
    )
    if not a.no_tour:
        out["tour"] = tour(env)
    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    m = np.where(env.wall, np.nan, occ.astype(float))
    im0 = ax[0].imshow(m, cmap="viridis")
    ax[0].set_title(f"frames per cell ({N} frames)")
    plt.colorbar(im0, ax=ax[0], fraction=0.035)
    hc = np.where(env.wall, np.nan, (ch >= 5).sum(-1).astype(float))
    im1 = ax[1].imshow(hc, cmap="magma", vmin=0, vmax=8)
    ax[1].set_title("heading bins (of 8) with >= 5 frames")
    plt.colorbar(im1, ax=ax[1], fraction=0.035)
    for i, (nm, col) in enumerate(zip(NAMES, ("#f29a18", "#8c33d9", "#e6c21a"))):
        ax[2].bar(np.arange(6) + (i - 1) * 0.27, region_tab[i], 0.27, label=nm, color=col)
    ax[2].set_xlabel("wall-colour region of the object's cell")
    ax[2].set_ylabel("episodes")
    ax[2].set_title(f"where present objects sit (chi2 p = {pr:.2f})")
    ax[2].legend()
    ax[3].bar(np.arange(3) - 0.2, [obj[n]["present_rate"] for n in NAMES], 0.4, label="present in episode")
    ax[3].bar(np.arange(3) + 0.2, [obj[n]["seen_in_episodes"] or 0 for n in NAMES], 0.4, label="seen | present")
    ax[3].set_xticks(range(3), NAMES)
    ax[3].set_ylim(0, 1)
    ax[3].legend()
    ax[3].set_title("objects")
    for x in ax[:2]:
        x.set_xticks([])
        x.set_yticks([])
    fig.tight_layout()
    fig.savefig(res_dir / "coverage.png", dpi=110)
    sd = Path(a.sheet) if a.sheet else d
    sd = ROOT / sd if not sd.is_absolute() else sd
    out["sheet"] = sheet(sd, res_dir / "sheet.png")
    (res_dir / "coverage.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "sheet"}, indent=1))


if __name__ == "__main__":
    main()
