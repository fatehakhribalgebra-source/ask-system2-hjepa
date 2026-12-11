"""The model walks the ant: level-1 H-JEPA model-predictive control toward an arm prototype (no expert).

Goal (user, 11 Dec): the PROTOTYPE of an arm = mean level-1 z_sv of real validation frames at that arm (A or B, fixed
T-maze layout). Every level-1 step (5 env steps): CEM over action chunks for H steps ahead; each candidate is rolled
out with the model's own predictor from the last 3 encoded frames; cost = sum over the horizon of ||z_sv_pred - g||^2
(z_sig ignored: cost weights a = 1, b = 0). The first chunk of the best plan is applied to the real env (raw joint
torques, 5 env steps), then the model re-encodes the new frame and replans.
Writes a replay page (camera, top view, distance to the goal) and a JSON summary.
  .venv-hjepa\\Scripts\\python.exe tools\\model_walk.py --ckpt <...object.ckpt> --goal A --out results\\train_tmaze\\model_walk_A
"""
import argparse, base64, io, json, os, sys, time
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "H-JEPA" / "h_jepa"))
sys.path.insert(0, str(REPO / "H-JEPA"))
from data import ZNorm  # noqa: E402
from envs.tmaze.tmaze_env import PLACES, make_tmaze_env  # noqa: E402

FS = 5
IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


class L1:
    def __init__(self, ckpt, dev, sv_dim=32):
        m = torch.load(ckpt, map_location="cpu", weights_only=False)
        m = getattr(m, "model", m).float().eval().to(dev)
        self.j, self.dev, self.sv = m.get_level(1), dev, sv_dim
        self.set_weights(1.0, 0.0)
        st = torch.load(Path(ckpt).parent / "normalizer.pt", map_location="cpu", weights_only=False)["stats"]
        self.zn = {k: ZNorm(torch.from_numpy(np.asarray(st[k]["mean"])).float().to(dev),
                            torch.from_numpy(np.asarray(st[k]["std"])).float().to(dev)) for k in ("action", "proprio")}

    @torch.no_grad()
    def encode(self, pixels, proprio):
        """pixels (N, 64, 64, 3) uint8, proprio (N, 27) -> z (N, 384)"""
        px = torch.as_tensor(pixels, device=self.dev).permute(0, 3, 1, 2)[:, None].float().div(255.0)
        px = px.sub(IM_MEAN.to(self.dev)).div(IM_STD.to(self.dev))
        pr = self.zn["proprio"](torch.as_tensor(proprio, device=self.dev, dtype=torch.float32))[:, None]
        out = self.j.encode({"pixels": px, "proprio": pr})
        return out["embed_0"][:, 0]

    def set_weights(self, a_sv, b_sig, dim=384):
        """cost weights per dimension: a on z_sv, b on z_sig (b = 0: z_sv only, as config cost_sig_weight)"""
        self.w = torch.full((dim,), float(b_sig), device=self.dev)
        self.w[: self.sv] = float(a_sv)

    def act_norm(self, raw):
        """raw (..., FS*8) in [-1, 1] -> the normalised 40-d level-1 action the model was trained on"""
        sh = raw.shape
        return self.zn["action"](raw.reshape(*sh[:-1], FS, 8)).reshape(sh)

    def rollout_cost_norm(self, hist_z, hist_a, cand, goal, last_n=2):
        """As H-JEPA's GD planner: cand (S, H, 40) already in the model's normalised action space, differentiable;
        cost = sum over the last `last_n` predicted steps of ||z_sv - g||^2 (cost_last_n = 2 in config/eval/ant_l2)."""
        S, H = cand.shape[:2]
        z = hist_z[None].expand(S, -1, -1)
        a = torch.cat([hist_a[None].expand(S, -1, -1), cand[:, :1]], 1)
        preds = []
        for t in range(H):
            zp = self.j.predict(z[:, -3:], self.j.action_embed(a[:, -3:]))[:, -1:]
            preds.append(zp)
            z = torch.cat([z, zp], 1)
            if t + 1 < H:
                a = torch.cat([a, cand[:, t + 1:t + 2]], 1)
        p = torch.cat(preds, 1)[:, -last_n:]
        return (((p - goal) ** 2) * self.w).sum((1, 2))

    @torch.no_grad()
    def rollout_cost(self, hist_z, hist_a, cand, goal):
        """hist_z (h, D) real encodings, hist_a (h-1, 40) normalised past actions, cand (S, H, 40) raw candidates."""
        S, H = cand.shape[:2]
        z = hist_z[None].expand(S, -1, -1)
        a = torch.cat([hist_a[None].expand(S, -1, -1), self.act_norm(cand[:, :1])], 1)
        cost = torch.zeros(S, device=self.dev)
        for t in range(H):
            zp = self.j.predict(z[:, -3:], self.j.action_embed(a[:, -3:]))[:, -1:]
            cost += (((zp[:, 0] - goal) ** 2) * self.w).sum(-1)
            z = torch.cat([z, zp], 1)
            if t + 1 < H:
                a = torch.cat([a, self.act_norm(cand[:, t + 1:t + 2])], 1)
        return cost


def prototype(model, home, data, place, n=600, seed=0):
    with h5py.File(Path(home) / f"{data}.h5", "r") as f:
        rows = np.flatnonzero(f["place"][:] == PLACES.index(place))
        rows = np.sort(np.random.default_rng(seed).choice(rows, min(n, len(rows)), replace=False))
        px = f["pixels"][rows]
        prop = np.concatenate([f["qpos"][rows][:, 2:], f["qvel"][rows]], 1)
    zs = []
    for k in range(0, len(rows), 200):
        zs.append(model.encode(px[k:k + 200], prop[k:k + 200]))
    z = torch.cat(zs)
    g = z.mean(0)
    # arrival threshold, the model's own: 90 % of real frames AT this place are this close to its prototype
    thr = float(torch.quantile((((z - g) ** 2) * model.w).sum(-1), 0.9))
    return g, len(rows), thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--goal", default="A")
    ap.add_argument("--sig-weight", type=float, default=0.0, help="weight b on z_sig in goal cost and arrival (z_sv weight 1)")
    ap.add_argument("--goals", default=None,
                    help="a route, e.g. C,H,A: walk to each prototype in turn; a leg is done when the model's own "
                         "distance to it stays under that place's threshold for 2 planning steps")
    ap.add_argument("--proto-data", default="tmaze_cue_food_64_val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--elites", type=int, default=30)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=600, help="env steps")
    ap.add_argument("--planner", choices=["gd", "cem"], default="gd",
                    help="gd = H-JEPA's GradientSolver settings (config/eval/ant_l2 level 1); cem = sampling")
    ap.add_argument("--gd-samples", type=int, default=25)
    ap.add_argument("--gd-steps", type=int, default=90)
    ap.add_argument("--gd-lr", type=float, default=0.06)
    ap.add_argument("--receding", type=int, default=2, help="level-1 blocks executed per plan (H-JEPA: 2)")
    ap.add_argument("--clip-sigma", type=float, default=0.0, help="clip normalised actions to +-this (0 = only [-1, 1] torques)")
    ap.add_argument("--out", default="results/train_tmaze/model_walk")
    a = ap.parse_args()
    home = os.environ.get("HJEPA_HOME", str(Path.home() / "hjepa_home"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    model = L1(a.ckpt, dev)
    model.set_weights(1.0, a.sig_weight)
    route = a.goals.split(",") if a.goals else [a.goal]
    protos = [prototype(model, home, a.proto_data, p) for p in route]
    for p, (_, n_p, thr) in zip(route, protos):
        print(f"goal {p}: prototype from {n_p} real frames, arrival threshold {thr:.2f}; device {dev}")
    gi, near = 0, 0
    goal, thr = protos[0][0], protos[0][2]
    legs = []
    food = route[-1] if route[-1] in "AB" else "A"

    env = make_tmaze_env(size=64)
    ob, info = env.reset(seed=a.seed, options=dict(game="tmaze", context=food, food_shown=True))
    frames, xys, dists, evs = [ob.copy()], [info["xy"].tolist()], [], []
    hist_z, hist_a = [], []
    m_a = model.zn["action"].mean.reshape(-1)[:8].repeat(FS)
    s_a = model.zn["action"].std.reshape(-1)[:8].repeat(FS)
    lo, hi = (-1 - m_a) / s_a, (1 - m_a) / s_a                     # raw torque range [-1, 1] in model units
    if a.clip_sigma:                                               # H-JEPA action_clip_sigma: stay near the data
        lo, hi = torch.clamp(lo, min=-a.clip_sigma), torch.clamp(hi, max=a.clip_sigma)
    plan, k_in_plan = None, 0
    mean = torch.zeros(a.horizon, FS * 8, device=dev)
    t0, steps, outcome = time.time(), 0, "none"
    while steps < a.max_steps:
        prop = np.concatenate([env.data.qpos[2:], env.data.qvel])[None]
        z = model.encode(ob[None], prop)[0]
        dists.append(float((((z - goal) ** 2) * model.w).sum()))
        if gi < len(route) - 1:                                    # route: has the model arrived at this leg's goal?
            near = near + 1 if dists[-1] < thr else 0
            if near >= 2:
                legs.append(dict(goal=route[gi], env_step=steps, xy=[round(v, 2) for v in xys[-1]]))
                if evs:
                    evs[-1] += f"  [model: arrived at {route[gi]}, next goal {route[gi + 1]}]"
                gi, near, plan = gi + 1, 0, None
                goal, thr = protos[gi][0], protos[gi][2]
        hist_z = (hist_z + [z])[-3:]
        hz = torch.stack(hist_z)
        ha = torch.stack(hist_a[-(len(hist_z) - 1):]) if len(hist_z) > 1 else torch.zeros(0, FS * 8, device=dev)
        if a.planner == "gd":
            if plan is None or k_in_plan >= a.receding:            # replan (receding horizon)
                warm = (torch.cat([plan[k_in_plan:], torch.zeros(k_in_plan, FS * 8, device=dev)])
                        if plan is not None else torch.zeros(a.horizon, FS * 8, device=dev))
                x = warm[None] + torch.randn(a.gd_samples, a.horizon, FS * 8, device=dev)   # var_scale 1
                x[0] = warm
                x = torch.max(torch.min(x, hi), lo).requires_grad_(True)
                opt = torch.optim.AdamW([x], lr=a.gd_lr)
                best_score, stall = float("inf"), 0
                for it in range(a.gd_steps):
                    c = model.rollout_cost_norm(hz, ha, x, goal)
                    c.sum().backward()
                    opt.step(); opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        x.data = torch.max(torch.min(x.data, hi), lo)
                    sc = float(c.min())
                    if sc < best_score * (1 - 1e-2):
                        best_score, stall = sc, 0
                    else:
                        stall += 1
                        if it + 1 >= 30 and stall >= 5:              # H-JEPA's early stop (min_its 30, patience 5)
                            break
                with torch.no_grad():
                    plan = x[model.rollout_cost_norm(hz, ha, x, goal).argmin()].detach()
                k_in_plan = 0
            act_norm = plan[k_in_plan]
            k_in_plan += 1
            raw = (act_norm * s_a + m_a).clamp(-1, 1)
        else:
            mu, sd = mean.clone(), torch.full_like(mean, 0.6)
            for _ in range(a.iters):                                   # CEM
                cand = (mu + sd * torch.randn(a.samples, *mu.shape, device=dev)).clamp(-1, 1)
                cand[0] = mu.clamp(-1, 1)
                c = model.rollout_cost(hz, ha, cand, goal)
                el = cand[c.topk(a.elites, largest=False).indices]
                mu, sd = el.mean(0), el.std(0) + 0.05
            best = mu.clamp(-1, 1)
            raw, act_norm = best[0], model.act_norm(best[0])
            mean = torch.cat([best[1:], torch.zeros(1, FS * 8, device=dev)])   # warm start: shift the plan
        chunk = raw.reshape(FS, 8).detach().cpu().numpy()
        for k in range(FS):                                        # the model's actions, straight to the ant
            ob, _, term, _, info = env.step(chunk[k])
            steps += 1
            if info["eating"] and outcome == "none":
                outcome = "ate"
            if info["wrong"] and outcome == "none":
                outcome = "ring"
            if term or env.data.qpos[2] < 0.3:
                break
        frames.append(ob.copy()); xys.append(info["xy"].tolist())
        p = int(info["place"])
        evs.append(("at " + PLACES[p] + "  " if p >= 0 else "") + ("eating" if info["eating"] else
                   "grey ring (no food)" if info["wrong"] else ""))
        hist_a = (hist_a + [act_norm.detach()])[-2:]
        if term:
            break
        if env.data.qpos[2] < 0.3:
            outcome = "flipped"
            break
    dt = time.time() - t0
    res = dict(route=route, seed=a.seed, outcome=outcome, legs_done=legs, last_goal=route[gi], env_steps=steps,
               seconds=round(dt, 1), start_dist=round(dists[0], 3), end_dist=round(dists[-1], 3), final_xy=xys[-1])
    print(json.dumps(res))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name(out.name + ".json").write_text(json.dumps(res, indent=1))
    from PIL import Image

    def b64(img):
        b = io.BytesIO(); Image.fromarray(img).save(b, format="PNG"); return base64.b64encode(b.getvalue()).decode()
    payload = dict(frames=[b64(f) for f in frames], xy=xys, dist=dists, ev=[""] + evs,
                   title=f"The model walks the ant (no expert), route {' -> '.join(route)}: legs done {[l['goal'] for l in legs]}, outcome {outcome}, {steps} env steps")
    out.with_name(out.name + ".html").write_text(HTML.replace("__DATA__", json.dumps(payload)), encoding="utf-8")
    print("wrote", out.with_name(out.name + ".html"))


HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Model walk</title>
<style>body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
.row{display:flex;gap:14px;flex-wrap:wrap}canvas,img{background:#fff;border:1px solid #ccc;border-radius:6px}
#cam{width:256px;height:256px;image-rendering:pixelated}.lab{font-size:13px;color:#555;margin:4px 0}
#t{width:480px;vertical-align:middle}button{padding:4px 10px}</style></head><body>
<h3 id="title"></h3>
<div><button id="play">Pause</button> <input id="t" type="range" min="0" value="0"> <span id="clock"></span></div>
<div class="row">
<div><div class="lab">the ant's camera (the model plans from this + body state)</div><img id="cam"><div class="lab" id="ev"></div></div>
<div><div class="lab">top view (A = left arm end, B = right, C = top)</div><canvas id="maze" width="256" height="292"></canvas></div>
<div><div class="lab">||z_sv - current goal prototype||^2 (the model's own distance; jumps when it switches goal)</div><canvas id="plot" width="360" height="256"></canvas></div>
</div>
<script>
const D=__DATA__, n=D.frames.length; let t=0, playing=true;
document.getElementById("title").textContent=D.title; const sl=document.getElementById("t"); sl.max=n-1;
const imgs=D.frames.map(b=>{const i=new Image(); i.src="data:image/png;base64,"+b; return i;});
const M=[[1,1,1,1,1,1,1],[1,1,1,0,1,1,1],[1,1,1,0,1,1,1],[1,1,1,0,1,1,1],[1,0,0,0,0,0,1],[1,1,1,0,1,1,1],[1,1,1,0,1,1,1],[1,1,1,1,1,1,1]];
const mv=document.getElementById("maze"), mx=mv.getContext("2d"), pv=document.getElementById("plot"), px=pv.getContext("2d");
function draw(){ document.getElementById("cam").src=imgs[t].src; document.getElementById("ev").textContent=D.ev[t]||" ";
 document.getElementById("clock").textContent=` step ${t*5} env steps`; sl.value=t;
 const u=36, ox=2, oy=mv.height-2; mx.clearRect(0,0,mv.width,mv.height);
 M.forEach((r,i)=>r.forEach((v,j)=>{mx.fillStyle=v?"#333":"#f2f2f2"; mx.fillRect(ox+j*u, oy-(i+1)*u, u, u);}));
 const P=q=>[ox+(q[0]+6)/4*u, oy-(q[1]+6)/4*u];
 mx.fillStyle="#555"; mx.font="bold 13px sans-serif"; [["A",-4,12],["B",12,12],["C",8,20],["H",8,12]].forEach(([s,x,y])=>{const [a,b]=P([x,y]); mx.fillText(s,a-4,b+18);});
 mx.strokeStyle="#e67e22"; mx.lineWidth=2; mx.beginPath(); for(let k=0;k<=t;k++){const [a,b]=P(D.xy[k]); k?mx.lineTo(a,b):mx.moveTo(a,b);} mx.stroke();
 const [a,b]=P(D.xy[t]); mx.fillStyle="#c0392b"; mx.beginPath(); mx.arc(a,b,6,0,7); mx.fill();
 const W=pv.width, H=pv.height, mxd=Math.max(...D.dist); px.clearRect(0,0,W,H); px.strokeStyle="#2c7fb8"; px.lineWidth=2; px.beginPath();
 D.dist.forEach((d,k)=>{const x=10+k/(D.dist.length-1)*(W-20), y=H-15-d/mxd*(H-30); k?px.lineTo(x,y):px.moveTo(x,y);}); px.stroke();
 const k=Math.min(t,D.dist.length-1); px.fillStyle="#c0392b"; px.beginPath(); px.arc(10+k/(D.dist.length-1)*(W-20), H-15-D.dist[k]/mxd*(H-30),5,0,7); px.fill(); }
setInterval(()=>{if(playing){t=(t+1)%n; draw();}},120);
document.getElementById("play").onclick=e=>{playing=!playing; e.target.textContent=playing?"Pause":"Play";};
sl.oninput=()=>{t=+sl.value; playing=false; document.getElementById("play").textContent="Play"; draw();};
imgs[0].onload=draw; draw();
</script></body></html>
"""

if __name__ == "__main__":
    main()
