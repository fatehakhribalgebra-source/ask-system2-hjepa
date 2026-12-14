"""Write results/paper/split.md from the result files, so every number in it comes straight from its JSON. 14 Dec 2026.
Also saves the fp16 checkpoints and their SHA-256.   python experiments/pointmaze_ego/write_split_report.py"""
import hashlib, json
from pathlib import Path
import torch
R = Path(__file__).resolve().parents[2]
S, C = R / "results/pointmaze_ego/split", R / "checkpoints/pointmaze_split"
J = lambda p: json.loads((R / p).read_text())
L = (10, 30, 100)
F = {l: J(f"results/pointmaze_ego/split/split_sv{l}_final.json") for l in L}
G = {l: J(f"results/pointmaze_ego/split/split_sv{l}.json") for l in L}
D = J("results/pointmaze_ego/split/diagnose.json")
cov = {s: J(f"results/pointmaze_ego/large_obj_{s}/coverage.json") for s in ("train", "val")}
ck = []
for l in L:
    st = torch.load(C / f"split_sv{l}.pt", map_location="cpu", weights_only=False)
    p = C / f"split_sv{l}_fp16.pt"
    torch.save(dict(model={k: v.half() for k, v in st["model"].items()}, args=st["args"], lam_sv=st["lam_sv"], step=st["step"]), p)
    ck.append((l, p.stat().st_size / 1e6, hashlib.sha256(p.read_bytes()).hexdigest()))
row = lambda name, f: f"| {name} | " + " | ".join(f(l) for l in L) + " |"
n = lambda *k, d=3: (lambda l: f"{__import__('functools').reduce(lambda a, b: a[b], k, F[l]):.{d}f}")
pc = lambda h: (lambda l: " / ".join(f"{100 * p['var_share']:.0f}% ({100 * p['by_heading16']:.0f}%)" for p in D[f"split_sv{l}"][h]["top_pcs"][:2]))
raw = D["raw_input"]
md = f"""# Split (SV map half + SIG event half), first-person PointMaze Large, 14 Dec 2026

**Result: negative. All three SVReg weights (10, 30, 100) failed the 10k-step gate, so no run went to 50k steps.**
No KL term and no top-k floor were used. Single seed (0) per weight.

## Gate at 10k steps (z_sv, val; `split_sv*.json`)

| SVReg weight | 10 | 30 | 100 | needed |
|---|---|---|---|---|
{row("xy R2", lambda l: f"{G[l]['gate']['xy_r2_sv']:.3f}")} 0.85 |
{row("path rho", lambda l: f"{G[l]['gate']['path_rho_sv']:.3f}")} 0.5 |

## Final checks on val, at step 10,000 (`split_sv*_final.json`)

| | sv10 | sv30 | sv100 |
|---|---|---|---|
{row("xy R2 from z_sv", n("map", "xy_r2_sv"))}
{row("path rho from z_sv", n("map", "path_rho_sv"))}
{row("participation ratio z_sv (of 192)", n("dims", "PR_sv", d=1))}
{row("participation ratio z_sig (of 192)", n("dims", "PR_sig", d=1))}
{row("food AUC from z_sig, linear probe", n("food", "auc_sig_linear"))}
{row("food AUC from z_sig, nearest exemplar", n("food", "auc_sig_nearest"))}
{row("cue purity, k-means on z_sig", n("cue", "purity_sig"))}
{row("cue purity, chance", n("cue", "chance_purity"))}
{row("cue from z_sig, linear balanced accuracy", n("cue", "linear_balanced_acc_sig"))}
{row("Gaussian MI(z_sv, z_sig), nats", n("mi", "gaussian_nats", d=1))}
{row("MI floor, rows shuffled", n("mi", "shuffled_rows_mean", d=2))}
{row("MI floor, episodes swapped", n("mi", "swapped_episodes_mean", d=2))}
{row("leak: xy R2 from z_sig", n("leaks", "xy_r2_sig"))}
{row("leak: cue from z_sv, linear balanced accuracy", n("leaks", "cue_linear_balanced_acc_sv"))}
{row("leak: food AUC from z_sv, linear probe", n("food", "auc_sv_linear"))}

Cue checks use {F[10]['cue']['n_looks_val']} val looks (A {F[10]['cue']['n_A']}, B {F[10]['cue']['n_B']}); food uses {F[10]['food']['n_val_eating']:,} eating and {F[10]['food']['n_val_driving']:,} other frames.

## What went wrong (`diagnose.json`)

| | sv10 | sv30 | sv100 |
|---|---|---|---|
{row("z_sv PC1 / PC2: variance share (share of the PC explained by heading)", pc("sv"))}
{row("path rho, only pairs with the same heading (< 20 deg)", lambda l: f"{D[f'split_sv{l}']['sv']['path_rho_same_heading']:.3f}")}

1. **The latent shrank to a few dimensions.** At weights 30 and 100 the two large ones are the agent's heading, so latent
   distance measures where the agent looks, not how far it is along the maze.
2. **The two halves did not split.** They carry the same information: MI is far above both floors, place is as readable
   from z_sig as from z_sv, and at weights 30 and 100 the cue is perfectly readable from z_sv.
3. **Food and cue information is in z_sig** (linear probes), but k-means finds the cue at about chance, so it is not a
   dominant direction there. It is in z_sv too, so this is no evidence for the split.
4. **The gate is high for these inputs.** A linear readout of the raw input (DINOv2 + proprio) gives xy R2
   {raw['xy_r2']:.3f} and path rho {raw['path_rho']:.3f}, both below the gate.

Likely cause, not tested: heading is given directly in the proprio and follows from the turn action, so it is the cheapest
thing that satisfies the variance floor. Nothing in the loss tells the two halves to hold different things.

## Setup and limits

- Data: {cov['train']['frames']:,} train frames ({cov['train']['episodes']:,} episodes, seed 0), {cov['val']['frames']:,} val frames ({cov['val']['episodes']} episodes, seed 777). Eating:
  {100 * cov['train']['eating']['share']:.1f}% / {100 * cov['val']['eating']['share']:.1f}% of frames. Object place vs wall-colour region: p = {cov['train']['object_vs_region_chi2']['p']:.2f} / {cov['val']['object_vs_region_chi2']['p']:.2f}.
- The simulator's eating flag in the proprio was set to 0 for the model; it was used for scoring only.
- SVReg weight changed between runs; slowness 0.1 (last 4 dims of z_sv) and SIGReg 0.09 stayed fixed. SIGReg = the repo's
  `sigreg`, per time step, 1024 directions.
- Same maze in train and val (new episodes), so this says nothing about new mazes.
- Not comparable one to one with the content-geometry paper (arXiv 2611.35007): it trains encoders from scratch on 5k (U-maze)
  and 20k (Medium) first-person frames, without objects, and has no Large maze.
- Data were collected with MuJoCo 4.1.0 (a separate environment); the main environment has 3.14.0.

## Files

- Code: `experiments/pointmaze_ego/train_split.py`, `eval_split.py`, `diagnose_split.py`, `write_split_report.py`
- Numbers, PCA maps and logs: `results/pointmaze_ego/split/`
- Checkpoints, fp16, step 10,000 (`checkpoints/pointmaze_split/`; sv100 is in git, the others are on the lab PC only):

| file | MB | SHA-256 |
|---|---|---|
""" + "".join(f"| split_sv{l}_fp16.pt | {mb:.1f} | `{h}` |\n" for l, mb, h in ck)
(R / "results/paper/split.md").write_text(md, encoding="utf-8")
print(md)
