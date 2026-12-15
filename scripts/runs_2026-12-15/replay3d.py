"""3D replay of game 1 with its latents: one self-contained HTML page. 15 Dec 2026.

Reads <folder>/game1.mp4 and game1_latents.npz (food_game.py / food_game_plan.py) and writes <folder>/game1_replay.html:
the agent's view, the maze, the geometry latent (3 main directions of the 4,000 reference views) and DINOv2's CLS token (3 main
directions of the game's own frames), all moving together. The maze is turned 90 degrees left, as the content-geometry paper draws it.

python scripts/runs_2026-12-15/replay3d.py results/pointmaze_ego/<folder> [game numbers, default 1]
"""
import base64
import io
import json
import sys
from pathlib import Path

import imageio
import numpy as np
from PIL import Image


def pcs(fit, *more):
    m = fit.mean(0)
    w, V = np.linalg.eigh(np.cov((fit - m).T))
    V = V[:, ::-1][:, :3]
    out = [(x - m) @ V for x in (fit, *more)]
    s = max(np.abs(out[0]).max(), 1e-9)
    return [np.round(o / s, 4).tolist() for o in out], float(w[::-1][:3].sum() / w.sum())


def turn(xy):
    """our world (row + 1, col + 1) -> the paper's picture (row, col)"""
    return np.stack([8 - xy[:, 1], xy[:, 0] - 1], 1)


def colour(p):
    u = np.clip((p - 0.5) / 6, 0, 1)
    c = np.array([[[255, 0, 220], [0, 40, 255]], [[255, 200, 0], [0, 255, 60]]], float)
    return ((1 - u[:, :1]) * ((1 - u[:, 1:]) * c[0, 0] + u[:, 1:] * c[0, 1]) + u[:, :1] * ((1 - u[:, 1:]) * c[1, 0] + u[:, 1:] * c[1, 1])).astype(int)


def main(d, g=1):
    z = np.load(d / f"game{g}_latents.npz")
    n = len(z["geometry"])
    ims = []
    for f in imageio.get_reader(d / f"game{g}.mp4"):
        b = io.BytesIO()
        Image.fromarray(f[16:240, :224]).save(b, "JPEG", quality=72)
        ims.append(base64.b64encode(b.getvalue()).decode())
    assert len(ims) == n, (len(ims), n)
    (bank, geo), vg = pcs(z["bank_geometry"].astype(np.float32), z["geometry"].astype(np.float32))
    (dino,), vd = pcs(z["dino_cls"].astype(np.float32))
    here, bel, yaw = turn(z["xy"]), turn(z["believed_xy"]), z["yaw"]
    bp = turn(z["bank_xy"])
    data = dict(n=n, ims=ims, bank=bank, bankc=colour(bp).tolist(), geo=geo, dino=dino, vg=vg, vd=vd, xy=np.round(here, 3).tolist(), bel=np.round(bel, 3).tolist(),
                yaw=np.round(yaw, 3).tolist(), c=colour(here).tolist(), wall=np.rot90(z["wall"], 1).astype(int).tolist(), note=z["note"].tolist(),
                trial=z["trial"].tolist(), ctx=z["ctx"].tolist(), eat=z["eating"].astype(int).tolist(), driver=z["driver"].tolist(), dim=int(z["geometry"].shape[1]),
                places=[[str(k), *p] for k, p in zip(z["places"], turn(z["place_xy"]).tolist())])
    page = PAGE.replace("__DATA__", json.dumps(data)).replace("3D replay of game 1", f"3D replay of game {g}")
    (d / f"game{g}_replay.html").write_text(page, encoding="utf-8")
    print("wrote", d / f"game{g}_replay.html", n, "frames,", int(max(z["trial"])), "trials")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Cue and food game: 3D replay</title>
<style>
body{margin:0;font:14px/1.4 system-ui,sans-serif;background:#fff;color:#1c1c1c}main{max-width:1240px;margin:0 auto;padding:12px 16px}
h1{font-size:19px;margin:0 0 8px}h2{font-size:14px;margin:0 0 4px;font-weight:600}
.g{display:grid;grid-template-columns:300px minmax(0,1.35fr) minmax(0,1fr);gap:14px}canvas,img{width:100%;display:block;border:1px solid #ddd;border-radius:6px;box-sizing:border-box}
.d{cursor:grab;touch-action:none}.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:0 0 10px}.bar input{flex:1;min-width:160px}
button,select{font:inherit;padding:6px 11px;border:1px solid #bbb;border-radius:6px;background:#fff;color:#1c1c1c}button{cursor:pointer;min-width:70px}
#s{font-size:15px;min-height:22px;margin-bottom:8px}p{color:#555;margin:6px 0}.sp{height:10px}@media(max-width:900px){.g{grid-template-columns:1fr}}
</style></head><body><main><h1>Cue and food game: 3D replay of game 1</h1>
<div class="bar"><button id="play">Pause</button><select id="tr" aria-label="Trial"></select><select id="sp" aria-label="Speed"><option value="6">0.5x</option><option value="12" selected>1x</option><option value="24">2x</option><option value="48">4x</option></select><input id="t" type="range" min="0" value="0" aria-label="Frame"><span id="f"></span></div>
<div id="s"></div>
<div class="g"><div><h2>What the agent sees</h2><img id="im" alt="Agent's view"><div class="sp"></div><h2>Where it is</h2><canvas id="m" width="600" height="600"></canvas><p>Black arrow: true place. Red ring: where it believes it is. Yellow: this trial's cheese.</p></div>
<div><h2 id="h1"></h2><canvas class="d" id="a" width="1100" height="1100"></canvas><p>Small dots: views of the empty maze, in the maze's colours. Black line: the agent's last 40 frames. Drag to rotate, scroll to zoom.</p></div>
<div><h2 id="h2"></h2><canvas class="d" id="b" width="900" height="900"></canvas><p>Every frame of the game. Grey: walking. Blue: cue view. Orange: eating, flag up.</p></div></div></main>
<script>
const D=__DATA__,$=i=>document.getElementById(i);let k=0,on=true,last=0;const V={a:{y:.6,p:.45,z:1},b:{y:.6,p:.45,z:1}};
$('h1').textContent=`Geometry latent (where): ${D.dim} numbers, shown in 3D (${Math.round(D.vg*100)}% of the variation)`;
$('h2').textContent=`DINOv2 (what): 384 numbers, shown in 3D (${Math.round(D.vd*100)}%)`;
$('t').max=D.n-1;const st=[...new Set(D.trial)];st.forEach(t=>{const o=document.createElement('option');o.value=D.trial.indexOf(t);o.textContent='Trial '+t;$('tr').append(o)});
const dc=D.note.map((q,i)=>D.eat[i]?[240,120,0]:(/^DINO: cue/.test(q)||(D.driver[i]==='show'&&/to C$/.test(q)))?[30,90,230]:[190,190,190]);
const M=$('m'),h=M.getContext('2d'),S=M.width/8,P=p=>[(p[1]+.5)*S,(p[0]+.5)*S];
function maze(){D.wall.forEach((r,i)=>r.forEach((v,j)=>{h.fillStyle=v?'#444':'#f7f7f7';h.fillRect(j*S,i*S,S+1,S+1)}));
 D.places.forEach((q,i)=>{const[x,y]=P([q[1],q[2]]),bait=i===2+D.ctx[k];h.fillStyle=bait?'#ffd21f':i===1?'#cfe0ff':'#e4e4e4';h.beginPath();h.arc(x,y,26,0,7);h.fill();h.fillStyle='#222';h.font='600 26px system-ui';h.textAlign='center';h.textBaseline='middle';h.fillText({H:'H',C:'Cue',A:'A',B:'B'}[q[0]],x,y)});
 h.lineWidth=4;h.strokeStyle='rgba(0,0,0,.45)';h.beginPath();let f=1;for(let i=Math.max(0,k-40);i<=k;i++){if(D.trial[i]!==D.trial[k])continue;const[x,y]=P(D.xy[i]);f?h.moveTo(x,y):h.lineTo(x,y);f=0}h.stroke();
 const[b,c]=P(D.bel[k]);h.strokeStyle='#d62728';h.lineWidth=5;h.beginPath();h.arc(b,c,15,0,7);h.stroke();
 const[x,y]=P(D.xy[k]),w=D.yaw[k],dx=Math.cos(w),dy=-Math.sin(w);h.fillStyle='#000';h.beginPath();h.moveTo(x+20*dx,y+20*dy);h.lineTo(x-11*dx-10*dy,y-11*dy+10*dx);h.lineTo(x-11*dx+10*dy,y-11*dy-10*dx);h.fill()}
function scene(id,X,C,path,r){const c=$(id),g=c.getContext('2d'),v=V[id],W=c.width,a=Math.cos(v.y),b=Math.sin(v.y),d=Math.cos(v.p),e=Math.sin(v.p),s=W*.44*v.z;
 const q=p=>{const x=p[0]*a-p[1]*b,y=p[0]*b+p[1]*a;return[W/2+x*s,W/2-(p[2]*d-y*e)*s,y*d+p[2]*e]};g.fillStyle='#fff';g.fillRect(0,0,W,W);
 X.map((p,i)=>[...q(p),i]).sort((m,n)=>n[2]-m[2]).forEach(p=>{g.fillStyle=`rgb(${C[p[3]]})`;g.globalAlpha=.55;g.beginPath();g.arc(p[0],p[1],r,0,7);g.fill()});g.globalAlpha=1;
 g.strokeStyle='#000';g.lineWidth=3;g.beginPath();let f=1;for(let i=Math.max(0,k-40);i<=k;i++){if(D.trial[i]!==D.trial[k])continue;const p=q(path[i]);f?g.moveTo(p[0],p[1]):g.lineTo(p[0],p[1]);f=0}g.stroke();
 const p=q(path[k]);g.fillStyle=D.eat[k]?'#f07800':'#d62728';g.strokeStyle='#fff';g.lineWidth=4;g.beginPath();g.arc(p[0],p[1],14,0,7);g.fill();g.stroke()}
function draw(){$('im').src='data:image/jpeg;base64,'+D.ims[k];$('t').value=k;$('f').textContent=(k+1)+' / '+D.n;$('tr').value=D.trial.indexOf(D.trial[k]);
 $('s').textContent=`Trial ${D.trial[k]}, cheese in ${'AB'[D.ctx[k]]}. ${D.note[k]}${D.eat[k]?' (eating, flag up)':''}. Move by: ${{model:'planner on the geometry latent',still:'standing still',show:'the agent stands still, the game shows it the place up close',reflex:'the game (turning it to the object)',scripted:'script'}[D.driver[k]]||D.driver[k]}`;
 maze();scene('a',D.bank,D.bankc,D.geo,4);scene('b',D.dino,dc,D.dino,5)}
function loop(t){if(on&&t-last>1000/+$('sp').value){last=t;k=(k+1)%D.n;draw()}requestAnimationFrame(loop)}
const set=v=>{on=v;$('play').textContent=on?'Pause':'Play'};$('play').onclick=()=>set(!on);$('t').oninput=e=>{set(false);k=+e.target.value;draw()};$('tr').onchange=e=>{k=+e.target.value;draw()};
for(const i of['a','b']){const c=$(i);let m=null;c.onpointerdown=e=>{m=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointermove=e=>{if(!m)return;V[i].y+=(e.clientX-m[0])*.008;V[i].p=Math.max(-1.57,Math.min(1.57,V[i].p+(e.clientY-m[1])*.008));m=[e.clientX,e.clientY];draw()};c.onpointerup=c.onpointercancel=()=>m=null;c.addEventListener('wheel',e=>{e.preventDefault();V[i].z=Math.max(.5,Math.min(6,V[i].z*Math.exp(-e.deltaY*.001)));draw()},{passive:false})}
draw();requestAnimationFrame(loop);
</script></body></html>"""

if __name__ == "__main__":
    for g in [int(x) for x in sys.argv[2:]] or [1]:
        main(Path(sys.argv[1]), g)
