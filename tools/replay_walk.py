"""Replay a validation walk: the ant's 64 px camera, its position on the maze, and its z_sv moving through the 3D map
(the cell-mean cloud of tools/map3d.py), in sync. One self-contained HTML page (frames embedded), no libraries.
  .venv-hjepa\\Scripts\\python.exe tools\\replay_walk.py --ckpt <...object.ckpt> --out results\\train_tmaze\\replay_A2.html
"""
import argparse, base64, io, json, os, sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import map_checks_tmaze as M  # noqa: E402
from map3d import colours  # noqa: E402


def png_b64(img):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(img).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", default="tmaze_cue_food_64_val")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--walk", type=int, default=-1, help="index among encoded episodes; -1 = longest")
    ap.add_argument("--sv-dim", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="results/train_tmaze/replay.html")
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
    eps, lab = M.encode_set(model, zn, home, a.val, a.episodes, 40)
    w = int(np.argmax([len(e[1][0]) for e in eps])) if a.walk < 0 else a.walk

    levels = {}
    for L in (1, 2, 3):
        z = np.concatenate([e[L][0][:, : a.sv_dim] for e in eps])
        xy = lab["xy"][np.concatenate([e[L][1] for e in eps])]
        ij = np.floor((xy + 2.0)).astype(int)
        keys, inv, cnt = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        zbar = np.zeros((len(keys), z.shape[1]))
        np.add.at(zbar, inv, z)
        zbar /= cnt[:, None]
        ok = cnt >= 3
        zbar, cxy = zbar[ok], keys[ok] - 2.0 + 0.5
        mu = zbar.mean(0)
        V = np.linalg.svd(zbar - mu, full_matrices=False)[2][:3]
        cloud = (zbar - mu) @ V.T
        scale = np.abs(cloud).max()
        walk = (eps[w][L][0][:, : a.sv_dim] - mu) @ V.T / scale
        levels[str(L)] = dict(cloud=np.round(cloud / scale, 4).tolist(), col=np.round(colours(cxy), 3).tolist(),
                              walk=np.round(walk, 4).tolist(), step=2 ** (L - 1))

    rows = eps[w][1][1]                                    # level-1 rows of the walk (every 5 env steps)
    with h5py.File(Path(home) / f"{a.val}.h5", "r") as f:
        frames = [png_b64(f["pixels"][int(r)]) for r in rows]
        ev = []
        for r in rows:
            r = int(r)
            s = "eating" if f["eating"][r] else "grey ring (no food)" if f["wrong"][r] else ""
            p = int(f["place"][r])
            ev.append(("at " + "HCAB"[p] + "  " if p >= 0 else "") + s)
        game = "colour game" if f["ep_game"][int(rows[0])] else "T-maze game"
        cue = ["red", "amber"][int(f["cue_id"][int(rows[0])])] if f["cue_id"][int(rows[0])] >= 0 else ""
        maze = [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 1, 1, 1], [1, 1, 1, 0, 1, 1, 1], [1, 1, 1, 0, 1, 1, 1],
                [1, 0, 0, 0, 0, 0, 1], [1, 1, 1, 0, 1, 1, 1], [1, 1, 1, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]]
    xy = lab["xy"][rows]
    payload = dict(levels=levels, frames=frames, xy=np.round(xy, 3).tolist(), ev=ev, maze=maze,
                   title=f"{Path(a.ckpt).stem}: validation walk {w} ({game}{', cue ' + cue if cue else ''}), "
                         f"{len(rows) * 5} env steps")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__DATA__", json.dumps(payload)), encoding="utf-8")
    print(f"walk {w}: {len(rows)} level-1 steps; wrote {out}")


HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Walk replay</title>
<style>
 body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
 .row{display:flex;gap:14px;align-items:flex-start;flex-wrap:wrap}
 canvas,img{background:#fff;border:1px solid #ccc;border-radius:6px}
 #cam{width:256px;height:256px;image-rendering:pixelated}
 #view{cursor:grab}
 .lab{font-size:13px;color:#555;margin:4px 0}
 button{margin-right:6px;padding:4px 10px}
 #t{width:520px;vertical-align:middle}
</style></head><body>
<h3 id="title"></h3>
<div><button id="play">Pause</button><input id="t" type="range" min="0" value="0">
 <span id="clock"></span> &nbsp; 3D level: <button data-l="1">1</button><button data-l="2">2</button><button data-l="3">3</button></div>
<div class="row">
 <div><div class="lab">the ant's camera (64 px, what the model sees)</div><img id="cam"><div class="lab" id="ev"></div></div>
 <div><div class="lab">where the ant is (top view)</div><canvas id="maze" width="256" height="292"></canvas></div>
 <div><div class="lab" id="vlab"></div><canvas id="view" width="460" height="420"></canvas></div>
</div>
<script>
const D = __DATA__;
let L = "1", t = 0, playing = true, yaw = 0.6, pitch = 0.4, zoom = 1;
const n = D.frames.length, slider = document.getElementById("t"); slider.max = n - 1;
document.getElementById("title").textContent = D.title;
const imgs = D.frames.map(b => { const im = new Image(); im.src = "data:image/png;base64," + b; return im; });
const cv = document.getElementById("view"), cx = cv.getContext("2d");
const mv = document.getElementById("maze"), mx = mv.getContext("2d");
function rgb(c, a){return `rgba(${c.map(v=>Math.round(v*255)).join(",")},${a})`;}
function proj(q, s){const cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const x=q[0]*cy-q[1]*sy, y0=q[0]*sy+q[1]*cy, y=y0*cp-q[2]*sp, z=y0*sp+q[2]*cp;
  return {x:cv.width/2+s*x, y:cv.height/2-s*z, d:y};}
function draw(){
  document.getElementById("cam").src = imgs[t].src;
  document.getElementById("ev").textContent = D.ev[t] || " ";
  document.getElementById("clock").textContent = ` step ${t*5} / ${n*5} env steps`;
  slider.value = t;
  // maze top view: cells 4 m, x = 4j-4, y = 4i-4
  const u = 36, ox = 2, oy = mv.height - 2;
  mx.clearRect(0,0,mv.width,mv.height);
  D.maze.forEach((r,i)=>r.forEach((v,j)=>{ mx.fillStyle = v ? "#333" : "#f2f2f2";
    mx.fillRect(ox + j*u, oy - (i+1)*u, u, u); }));
  const P = q => [ox + (q[0]+4+2)/4*u, oy - (q[1]+4+2)/4*u];
  mx.strokeStyle="#e67e22"; mx.lineWidth=2; mx.beginPath();
  for (let k=0;k<=t;k++){const [a,b]=P(D.xy[k]); k?mx.lineTo(a,b):mx.moveTo(a,b);} mx.stroke();
  const [a,b]=P(D.xy[t]); mx.fillStyle="#c0392b"; mx.beginPath(); mx.arc(a,b,6,0,7); mx.fill();
  // 3D: cloud + this level's z_sv path up to now
  const d = D.levels[L], s = Math.min(cv.width,cv.height)*0.4*zoom, k = Math.min(d.walk.length-1, Math.floor(t/d.step));
  document.getElementById("vlab").textContent = `level ${L} z_sv in 3D (dots: maze cells, coloured by position; line: this walk)`;
  cx.clearRect(0,0,cv.width,cv.height);
  d.cloud.map((q,i)=>({p:proj(q,s),c:d.col[i]})).sort((A,B)=>B.p.d-A.p.d)
    .forEach(o=>{cx.fillStyle=rgb(o.c,0.45); cx.beginPath(); cx.arc(o.p.x,o.p.y,4,0,7); cx.fill();});
  cx.strokeStyle="rgba(20,20,20,0.8)"; cx.lineWidth=1.5; cx.beginPath();
  for (let j=0;j<=k;j++){const p=proj(d.walk[j],s); j?cx.lineTo(p.x,p.y):cx.moveTo(p.x,p.y);} cx.stroke();
  const p = proj(d.walk[k], s); cx.fillStyle="#c0392b"; cx.beginPath(); cx.arc(p.x,p.y,7,0,7); cx.fill();
}
setInterval(()=>{ if(playing){ t = (t+1) % n; draw(); } }, 120);
document.getElementById("play").onclick = e => { playing = !playing; e.target.textContent = playing ? "Pause" : "Play"; };
slider.oninput = () => { t = +slider.value; playing = false; document.getElementById("play").textContent="Play"; draw(); };
document.querySelectorAll("button[data-l]").forEach(b => b.onclick = () => { L = b.dataset.l; draw(); });
let drag=null;
cv.onmousedown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];};
window.onmouseup=()=>{drag=null;};
window.onmousemove=e=>{if(!drag)return; yaw=drag[2]+(e.clientX-drag[0])*0.01;
  pitch=Math.max(-1.5,Math.min(1.5,drag[3]+(e.clientY-drag[1])*0.01)); draw();};
cv.onwheel=e=>{e.preventDefault(); zoom*=e.deltaY<0?1.1:1/1.1; draw();};
imgs[0].onload = draw; draw();
</script></body></html>
"""

if __name__ == "__main__":
    main()
