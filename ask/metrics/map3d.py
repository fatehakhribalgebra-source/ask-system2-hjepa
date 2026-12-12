# Copied from tools/map3d.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""The z_sv map in 3D: per level, the cell-mean z_sv (1 m cells over validation walks) at its top-3 principal
components, coloured by where the cell is in the maze (red = +x / right, blue = +y / up the stem, so neighbouring
cells get similar colours). A smooth map shows the maze's plus shape as a smooth colour-ordered surface.
Writes <out>.png (two views per level) and <out>.html (drag to rotate, choose the level; no external libraries).
  .venv-hjepa\\Scripts\\python.exe tools\\map3d.py --ckpt <...object.ckpt> --out results\\train_tmaze\\map3d_A2
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import map_checks_tmaze as M  # noqa: E402


def colours(xy):
    lo, hi = xy.min(0), xy.max(0)
    u = (xy - lo) / (hi - lo + 1e-9)
    return np.stack([0.15 + 0.8 * u[:, 0], 0.35 + 0.0 * u[:, 0], 0.15 + 0.8 * u[:, 1]], 1).clip(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vals", nargs="+", default=["tmaze_cue_food_64_val", "tmaze_obj_64_val"])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--sv-dim", type=int, default=32)
    ap.add_argument("--cell", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="results/train_tmaze/map3d")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    home = os.environ.get("HJEPA_HOME", str(Path.home() / "hjepa_home"))
    model = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = getattr(model, "model", model).float().eval()
    for j in model.jepas:
        j.target_length = None
    norm = torch.load(Path(a.ckpt).parent / "normalizer.pt", map_location="cpu", weights_only=False)["stats"]
    zn = {k: M.ZNorm(torch.from_numpy(np.asarray(norm[k]["mean"])).float(),
                     torch.from_numpy(np.asarray(norm[k]["std"])).float()) for k in ("action", "proprio")}
    per_level = {L: ([], []) for L in (1, 2, 3)}
    for name in a.vals:
        eps, lab = M.encode_set(model, zn, home, name, a.episodes, 40)
        for e in eps:
            for L in (1, 2, 3):
                per_level[L][0].append(e[L][0][:, : a.sv_dim])
                per_level[L][1].append(lab["xy"][e[L][1]])
    data = {}
    for L in (1, 2, 3):
        z, xy = np.concatenate(per_level[L][0]), np.concatenate(per_level[L][1])
        ij = np.floor((xy + 2.0) / a.cell).astype(int)
        keys, inv, cnt = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        zbar = np.zeros((len(keys), z.shape[1]))
        np.add.at(zbar, inv, z)
        zbar /= cnt[:, None]
        ok = cnt >= 3
        zbar, cxy = zbar[ok], keys[ok] * a.cell - 2.0 + a.cell / 2
        zc = zbar - zbar.mean(0)
        U, S, Vt = np.linalg.svd(zc, full_matrices=False)
        p = zc @ Vt[:3].T
        p /= np.abs(p).max()
        var = (S[:3] ** 2 / (S ** 2).sum()).round(3).tolist()
        data[L] = dict(p=p, xy=cxy, col=colours(cxy), var=var)
        print(f"L{L}: {ok.sum()} cells, top-3 PCs explain {sum(var):.0%} of the cell-mean z_sv variance")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 13))
    for r, L in enumerate((1, 2, 3)):
        d = data[L]
        ax = fig.add_subplot(3, 3, 3 * r + 1)
        ax.scatter(d["xy"][:, 0], d["xy"][:, 1], c=d["col"], marker="s", s=26)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"L{L}: maze cells (colour key)", fontsize=9)
        for c, (elev, azim) in enumerate(((25, -60), (60, 30))):
            ax = fig.add_subplot(3, 3, 3 * r + 2 + c, projection="3d")
            ax.scatter(d["p"][:, 0], d["p"][:, 1], d["p"][:, 2], c=d["col"], s=18, depthshade=False)
            ax.view_init(elev=elev, azim=azim)
            ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
            ax.set_title(f"L{L} z_sv in 3D (PCs explain {sum(d['var']):.0%})", fontsize=9)
    fig.suptitle(f"z_sv map in 3D: one point per 1 m maze cell, coloured by position ({Path(a.ckpt).stem})")
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=85)

    payload = {str(L): dict(p=np.round(d["p"], 4).tolist(), xy=np.round(d["xy"], 2).tolist(),
                            col=np.round(d["col"], 3).tolist(), var=d["var"]) for L, d in data.items()}
    html = HTML.replace("__DATA__", json.dumps(payload)).replace("__TITLE__", Path(a.ckpt).stem)
    out.with_suffix(".html").write_text(html, encoding="utf-8")
    print("wrote", out.with_suffix(".png"), out.with_suffix(".html"))


HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>z_sv map in 3D</title>
<style>
 body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
 .row{display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap}
 canvas{background:#fff;border:1px solid #ccc;border-radius:6px}
 #view{cursor:grab}
 button{margin-right:6px;padding:4px 10px}
 p{max-width:720px;font-size:14px}
</style></head><body>
<h2>z_sv map in 3D (__TITLE__)</h2>
<p>One point per 1 m maze cell: the cell's average z_sv at its top-3 principal components. Colour = where the cell is
(right of the maze = red, up the stem = blue). A good map keeps neighbouring cells together and shows the maze's
plus shape. Drag to rotate, scroll to zoom.</p>
<div><button data-l="1">Level 1</button><button data-l="2">Level 2</button><button data-l="3">Level 3</button>
<span id="info"></span></div>
<div class="row"><canvas id="view" width="640" height="560"></canvas><canvas id="key" width="260" height="260"></canvas></div>
<script>
const D = __DATA__;
let L = "1", yaw = 0.6, pitch = 0.4, zoom = 1;
const cv = document.getElementById("view"), cx = cv.getContext("2d");
const kv = document.getElementById("key"), kx = kv.getContext("2d");
function rgb(c){return `rgb(${c.map(v=>Math.round(v*255)).join(",")})`;}
function draw(){
  const d = D[L], W = cv.width, H = cv.height, s = Math.min(W,H)*0.38*zoom;
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const pts = d.p.map((q,i)=>{const x=q[0]*cy - q[1]*sy, y0=q[0]*sy + q[1]*cy;
    const y = y0*cp - q[2]*sp, z = y0*sp + q[2]*cp; return {x:W/2 + s*x, y:H/2 - s*z, depth:y, c:d.col[i]};});
  pts.sort((a,b)=>b.depth-a.depth);
  cx.clearRect(0,0,W,H);
  const ax = [[1,0,0,"PC1"],[0,1,0,"PC2"],[0,0,1,"PC3"]];
  cx.strokeStyle="#bbb"; cx.fillStyle="#888"; cx.font="12px sans-serif";
  for (const [a,b,c,t] of ax){const x=a*cy-b*sy, y0=a*sy+b*cy, z=y0*sp+c*cp;
    cx.beginPath(); cx.moveTo(W/2,H/2); cx.lineTo(W/2+s*0.6*x, H/2-s*0.6*z); cx.stroke();
    cx.fillText(t, W/2+s*0.65*x, H/2-s*0.65*z);}
  for (const p of pts){cx.fillStyle=rgb(p.c); cx.beginPath(); cx.arc(p.x,p.y,5,0,7); cx.fill();}
  document.getElementById("info").textContent =
    `  level ${L}: ${d.p.length} cells; top-3 PCs explain ${Math.round(100*d.var.reduce((a,b)=>a+b,0))}% of the variance`;
  const xs=d.xy.map(q=>q[0]), ys=d.xy.map(q=>q[1]), x0=Math.min(...xs), x1=Math.max(...xs), y0=Math.min(...ys), y1=Math.max(...ys);
  const k = 230/Math.max(x1-x0, y1-y0); kx.clearRect(0,0,260,260);
  kx.fillStyle="#555"; kx.font="12px sans-serif"; kx.fillText("maze cells (colour key)", 8, 14);
  d.xy.forEach((q,i)=>{kx.fillStyle=rgb(d.col[i]); kx.fillRect(15+(q[0]-x0)*k, 250-(q[1]-y0)*k-6, 7, 7);});
}
let drag=null;
cv.onmousedown=e=>{drag=[e.clientX,e.clientY,yaw,pitch]; cv.style.cursor="grabbing";};
window.onmouseup=()=>{drag=null; cv.style.cursor="grab";};
window.onmousemove=e=>{if(!drag)return; yaw=drag[2]+(e.clientX-drag[0])*0.01;
  pitch=Math.max(-1.5,Math.min(1.5,drag[3]+(e.clientY-drag[1])*0.01)); draw();};
cv.onwheel=e=>{e.preventDefault(); zoom*=e.deltaY<0?1.1:1/1.1; draw();};
document.querySelectorAll("button").forEach(b=>b.onclick=()=>{L=b.dataset.l; draw();});
draw();
</script></body></html>
"""

if __name__ == "__main__":
    main()
