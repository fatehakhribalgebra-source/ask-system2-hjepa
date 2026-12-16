"""One game of the cue and food game as a 3D page in the style of the 14 Dec split pages. 15 Dec 2026.

Floor = the geometry latent's first 2 principal axes (fitted on the empty-maze reference views in the latents file).
Height = frozen DINOv2 CLS on PC1, PC2 or PC3 (fitted on the game's own frames), measured from the mean walking view, so plain
maze views lie near the floor and the cue and the cheese stand up. Every frame stands on the floor point the geometry head gave it.
The places H, C, A, B are the mean floor points of the reference views within 0.35 m of each place. Arrows: System 2's go-to action
out of the place the agent last was at (the edge u = z_to - z_from), the chosen one lit.

python scripts/runs_2026-12-15/game_split3d.py <results folder> <game> <out.html> [title]
"""
import base64
import io
import json
import sys
from pathlib import Path

import imageio
import numpy as np
from PIL import Image


def pca(fit, k):
    m = fit.mean(0)
    w, V = np.linalg.eigh(np.cov((fit - m).T))
    return m, V[:, ::-1][:, :k], w[::-1] / w.sum()


def main(d, g, out, title=None):
    d = Path(d)
    z = np.load(d / f"game{g}_latents.npz")
    res = json.loads((d / "results.json").read_text())
    trials = res["games"][g - 1]
    n = len(z["geometry"])
    ims = []
    for f in imageio.get_reader(d / f"game{g}.mp4"):
        b = io.BytesIO()
        Image.fromarray(f[16:240, :224]).save(b, "JPEG", quality=68)
        ims.append(base64.b64encode(b.getvalue()).decode())
    assert len(ims) == n, (len(ims), n)

    bank, geo = z["bank_geometry"].astype(np.float32), z["geometry"].astype(np.float32)
    m, V, vg = pca(bank, 2)
    fb, fg = (bank - m) @ V, (geo - m) @ V
    note, drv, eat, trial, ctx = z["note"].astype(str), z["driver"].astype(str), z["eating"].astype(bool), z["trial"].astype(int), z["ctx"].astype(int)
    bxy = z["bank_xy"]
    places = {}
    for p, xy in zip(z["places"].astype(str), z["place_xy"]):
        near = np.linalg.norm(bxy - xy, axis=1) < 0.35
        places[p] = (fb[near].mean(0) if near.any() else fb[np.argmin(np.linalg.norm(bxy - xy, axis=1))]).round(3).tolist()

    # what each frame is
    # the cue is in front of the agent: it reads the cue, or it is walking to C and already within 0.7 m of it
    pxy = dict(zip(z["places"].astype(str), z["place_xy"]))
    near_c = np.linalg.norm(z["xy"] - pxy["C"], axis=1) < 0.7
    kind = np.array(["walk"] * n, dtype=object)
    for i in range(n):
        if eat[i]:
            kind[i] = "food"
        elif note[i].startswith("DINO: cue") or (note[i].endswith("to C") and near_c[i]):
            kind[i] = "cue"
        elif drv[i] == "show" or note[i].startswith("watching") or note[i] == "DINO: no food":
            kind[i] = "arm"

    dn = z["dino_cls"].astype(np.float32)
    dm, dV, vd = pca(dn, 3)
    dp = (dn - dm) @ dV
    base = dp[kind == "walk"].mean(0)
    ext = float(np.ptp(np.r_[fb, fg], 0).max())

    # timeline: where the agent last was and where System 2 sends it
    frm, to, prev_t, last = [], [], None, "H"
    for i in range(n):
        if trial[i] != prev_t:
            prev_t, last = trial[i], "H"
        if note[i].startswith("System 2: go to "):
            tgt = note[i][-1]
            frm.append(last)
            to.append(tgt)
        else:
            if i and note[i - 1].startswith("System 2: go to "):          # a walk just ended: where did it arrive?
                last = "C" if note[i].startswith("DINO: cue") else note[i][-1] if note[i].startswith("watching") else note[i - 1][-1]
            frm.append(last)
            to.append(None)
    done = {t["trial"]: t["ate"] for t in trials}
    tally = []
    for i in range(n):
        so_far = sum(done[t] for t in range(1, trial[i]))
        tally.append(f"food {so_far} of {trial[i] - 1} trials so far")
    txt = []
    for i in range(n):
        s = note[i]
        if s.startswith("System 2: go to "):
            s = f"System 2: go to {'the cue' if s[-1] == 'C' else 'arm ' + s[-1]}" + (" (the agent stands still, the game shows it the place up close)" if drv[i] == "show" else "")
        elif s.startswith("DINO: cue"):
            s = f"DINOv2 reads the cue: group {s[-1]}"
        elif s == "DINO: FOOD":
            s = "DINOv2: food (flag up)"
        elif s == "DINO: no food":
            s = "DINOv2: no food here"
        elif s.startswith("watching"):
            s = f"watching arm {s[-1]} up close"
        txt.append(s)

    D = {}
    for key, ax in (("pc1", 0), ("pc2", 1), ("pc3", 2)):
        h = dp[:, ax] - base[ax]
        K = 0.6 * ext / float(np.abs(h).max())
        D[key] = dict(K=round(K, 4), zmax=round(float(np.abs(h).max()) * K, 3), zlab=f"DINOv2 PC{ax + 1} {round(vd[ax] * 100)}%",
                      h=np.round(h * K, 3).tolist())
    s = res["summary"] if g == len(res["games"]) else None
    food = sum(t["ate"] for t in trials)
    half = sum(t["ate"] for t in trials[len(trials) // 2:])
    cue_first = sum(t["cue_first"] for t in trials[len(trials) // 2:])
    stuck = [t["trial"] for t in trials if t["path"].count("C") > 1]
    common = dict(n=n, floor_var=[round(float(v), 3) for v in vg[:2]], bank=np.round(fb, 3).tolist(), pts=np.round(fg, 3).tolist(),
                  bxy=np.round((bxy - bxy.min(0)) / np.ptp(bxy, 0), 3).tolist(), xy=np.round((z["xy"] - bxy.min(0)) / np.ptp(bxy, 0), 3).tolist(),
                  places=places, kind=kind.tolist(), cueb=res['args'].get('block','block'), frm=frm, to=to, txt=txt, tally=tally, trial=trial.tolist(), ctx=ctx.tolist(),
                  n_trials=len(trials), ims=ims,
                  facts=[["Food", f"{food} of {len(trials)}", f"{half} of {len(trials) - len(trials) // 2} in the second half"],
                         ["Cue first, second half", f"{cue_first} of {len(trials) - len(trials) // 2}", "System 2 looks at the cue before it picks an arm"],
                         ["Floor", f"geometry {round(float(vg[:2].sum()) * 100)}%", f"of the {len(bank)} empty-maze views on the head's first 2 axes"],
                         ["Height", "DINOv2 CLS", "raw, frozen; measured from the mean walking view"],
                         ["Back to the cue", ", ".join(map(str, stuck)) or "never", "trials where it went to the cue more than once"]])
    title = title or f"Game {g}: the cue and food game in the geometry latent, lifted by what DINOv2 saw"
    tpl = (Path(__file__).parent / "game_split3d_template.html").read_text(encoding="utf-8")
    page = tpl.replace("<<DATA>>", json.dumps(D, separators=(",", ":"))).replace("<<COMMON>>", json.dumps(common, separators=(",", ":"))).replace("<<TITLE>>", title)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(page, encoding="utf-8")
    print("wrote", out, n, "frames", f"{len(page) / 1e6:.1f} MB", "food", food, "second half", half)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
