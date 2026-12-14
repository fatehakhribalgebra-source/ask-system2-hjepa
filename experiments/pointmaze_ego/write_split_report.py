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
    ck.append((f"split_sv{l}", p.stat().st_size / 1e6, hashlib.sha256(p.read_bytes()).hexdigest()))
row = lambda name, f: f"| {name} | " + " | ".join(f(l) for l in L) + " |"
n = lambda *k, d=3: (lambda l: f"{__import__('functools').reduce(lambda a, b: a[b], k, F[l]):.{d}f}")
pc = lambda h: (lambda l: " / ".join(f"{100 * p['var_share']:.0f}% ({100 * p['by_heading16']:.0f}%)" for p in D[f"split_sv{l}"][h]["top_pcs"][:2]))
raw = D["raw_input"]
N = ("lab_sv10", "paperkl_sv10", "paperkl_sv30", "paperkl_sv100")
X = {k: J(f"results/pointmaze_ego/split/{k}_final.json") for k in N}
Y = {k: J(f"results/pointmaze_ego/split/{k}.json") for k in N}
for k in N:
    st = torch.load(C / f"{k}.pt", map_location="cpu", weights_only=False)
    p = C / f"{k}_fp16.pt"
    torch.save(dict(model={q: v.half() if v.is_floating_point() else v for q, v in st["model"].items()}, args=st["args"],
                    lam_sv=st["lam_sv"], step=st["step"]), p)
    ck.append((k, p.stat().st_size / 1e6, hashlib.sha256(p.read_bytes()).hexdigest()))
def r4(name, *k, d=3):
    import functools
    return f"| {name} | " + " | ".join(f"{functools.reduce(lambda a, b: a[b], k, X[q]):.{d}f}" for q in N) + " |"
g4 = lambda name, key: f"| {name} | " + " | ".join(f"{Y[q]['gate'][key]:.3f}" for q in N) + " |"
kl_end = {k: Y[k]["train_log"][-1]["kl"] for k in N[1:]}
P = [("med_slow_lam10", "1. region colours, pre-activation ResNet, loss summed"), ("paper_slow_lam10", "2. random stripes, plain 5-block ResNet, loss summed"),
     ("labcode_slow_lam10", "3. as 2, with the lab's earlier code, loss averaged"), ("theirs_slow_lam10", "4. as 3, world + driving matched to the paper's picture and video"),
     ("theirs_slow_lam1", "5. as 4, whole regulariser x 0.1"), ("theirs_dino_lam1", "6. as 5, but FROZEN DINOv2 + the lab projector as a where head (same frames)"),
     ("paper_sig_lam10", "SIGReg-BN alone, world of 2, loss summed, weight 10")]
Q = {k: J(f"results/pointmaze_ego/split/{k}_final.json") for k, _ in P}
K = ("xy_r2", "geodesic_rho", "local_rho", "map_score", "heading_r2", "PR")
paper_rows = "\n".join(f"| {nm} | " + " | ".join(f"{Q[k][q]:.2f}" for q in K) + " |" for k, nm in P)
WH = [k for k in ("where_lam1", "where_lam0.1") if (S / f"{k}_final.json").exists()]
W = {k: J(f"results/pointmaze_ego/split/{k}_final.json") for k in WH}
DW = J("results/pointmaze_ego/split/dino_what.json")["cls_384"]
wrow = lambda nm, q, d: f"| {nm} | " + " | ".join(f"{W[k][q]:.3f}" for k in WH) + f" | {d} |"
DM = J("results/pointmaze_ego/split/dino_what_matched.json")
for k in ["theirs_slow_lam1", "theirs_slow_lam10", "theirs_dino_lam1", "theirs_dino_mix_lam1"] + WH:
    st = torch.load(C / f"{k}.pt", map_location="cpu", weights_only=False)
    p = C / f"{k}_fp16.pt"
    torch.save(dict(model={q: v.half() if v.is_floating_point() else v for q, v in st["model"].items()}, args=st["args"],
                    lam_sv=st["lam_sv"], step=st["step"]), p)
    ck.append((k, p.stat().st_size / 1e6, hashlib.sha256(p.read_bytes()).hexdigest()))
FG = J("results/pointmaze_ego/food_game/results.json")
def game(name):
    r = J(f"results/pointmaze_ego/{name}/results.json")
    s, x = r["summary"], [q for g in r["games"] for q in g]
    n, m = r["args"]["trials"], [q for q in x if not q["ate"]]
    c = [q for q in x if q["trial"] > n // 2 and q["cue_first"]]
    l = [q for q in x if q["trial"] > n - 4]
    return [f"{100 * s['food_first_half']:.0f}%", f"{100 * s['food_second_half']:.0f}%", f"{sum(q['ate'] for q in l)}/{len(l)}", f"{sum(q['ate'] for q in c)}/{len(c)}",
            f"{100 * s['walks_reached_goal']:.0f}%", f"{s['where_error_median_m']:.2f} / {s['where_error_95pct_m']:.1f} m", str(sum(q["cue_first"] and q["sensed"] is None for q in m)),
            str(sum(q["cue_first"] and q["sensed"] is not None for q in m)), str(sum(not q["cue_first"] for q in m))]
COLOUR = "\n".join(f"| {nm} | {p} | {w} | {y} |" for nm, p, w, y in zip(
    ("food, trials 1-8", "food, trials 9-16", "food, last 4 trials", "food after looking at the cue first, trials 9-16", "walks that reached their goal",
     "place error, median / 95th percentile", "missed: stuck after the cue", "missed: wrong arm after the cue", "missed: guessed without looking"), game("food_game"), game("food_game_white"), game("food_game_pyramid")))
FS, FA = FG["summary"], [x for g in FG["games"] for x in g]
nt = FG["args"]["trials"]
last = [x for x in FA if x["trial"] > nt - 4]
cue2 = [x for x in FA if x["trial"] > nt // 2 and x["cue_first"]]
miss = [x for x in FA if not x["ate"]]
LATE = f"""## Evening: the cue and food game (first-person Medium, {FG["args"]["games"]} games x {nt} trials)

Friston T-maze: a ball at C means food in arm A, a block means arm B; System 2 (`tmaze.py`, learn_soph) must learn that from
the food. What = raw DINOv2 (nothing trained). Where = Slow SVReg head on DINOv2; the agent steers by it. `game1.mp4`.

| | result |
|---|---|
| food, trials 1-{nt // 2} | {100 * FS["food_first_half"]:.0f}% |
| food, trials {nt // 2 + 1}-{nt} | {100 * FS["food_second_half"]:.0f}% |
| food, last 4 trials | {sum(x["ate"] for x in last)}/{len(last)} |
| food when it looked at the cue first, trials {nt // 2 + 1}-{nt} | {sum(x["ate"] for x in cue2)}/{len(cue2)} |
| cue reads that kept one group per object (2-means on {FG["args"]["looks"]} unlabeled looks) | {round(FS["cue_consistent"] * FS["cue_reads"])}/{FS["cue_reads"]} |
| food sense agrees with the simulator | {round(FS["food_sense_agrees"] * FS["arm_visits"])}/{FS["arm_visits"]} |
| walks that reached their goal | {100 * FS["walks_reached_goal"]:.0f}% of {FS["walks"]} |
| place error while playing, median | {FS["where_error_median_m"]:.2f} m |

- Picking an arm blindly gives 50%. The game has no comparison agent here (no cue, scrambled cue), and all games share one set of
  cue groups and one world.
- What is scripted or given: the maze graph and shortest paths, the start place, turning to face the cue, and the last step to the feeding spot
  (simulator positions, done the same way with and without food). System 1 is not a learned planner.
- The place readout uses recorded poses of reference views (the 40k training frames + {FG["args"]["ref_views"]:,} views in random directions).
- The first where head (`theirs_dino_lam1`) was not usable: trained on smooth driving only, it got lost when facing walls. It was
  retrained with 20k extra frames of turning drives (`theirs_dino_mix_lam1`, no objects). An object in view still disturbs the place sense.
- Of the {len(miss)} trials without food, {sum(not x["cue_first"] for x in miss)} picked an arm without looking at the cue first, {sum(x["cue_first"] and x["sensed"] is None for x in miss)} looked but never reached an arm (stuck at C), and
  {sum(x["cue_first"] and x["sensed"] is not None for x in miss)} looked and went to the empty arm. It can get badly lost: the 95th percentile of the place error is {FS["where_error_95pct_m"]:.1f} m.
- The tracker, the food window and the head were fixed on short trial games before this run; this run was done once.

### Same 8 games with a WHITE block or a WHITE PYRAMID (`food_game_white/`, `food_game_pyramid/`)

| | violet block | white block | white pyramid |
|---|---|---|---|
{COLOUR}

Violet is also a wall colour; with a white block (a colour not on the walls; the palest wall colour is a light blue) the agent
no longer gets lost at the cue. Only cue B changed; same seeds, same model, nothing retrained. The numbers in
the first table are for the violet block. The remaining wrong arms are early trials, before the cue is learned.

## Afternoon 1: the paper's Slow SVReg, recreated (first-person Medium, 20k frames, 20k steps)

| run (Slow SVReg alone, from scratch, weight 10 unless noted) | xy R2 | path rho | local rho | map score | heading R2 | eff. dim |
|---|---|---|---|---|---|---|
{paper_rows}
| **paper, Figure 8** (Slow SVReg / SIGReg-BN) | - | - | - | - | - | **4.6** / 16.7 |

- **Run 5 gives the paper's thin, branching map** (`pca3_medium.png`, `theirs_slow_lam1_pca.png`) with eff. dim {Q['theirs_slow_lam1']['PR']:.1f} (paper 4.6).
- What was wrong before: our maze had plain region colours (places looked alike), a camera that was too high, walls that
  were too short, and swerving driving; the encoder was the Cube / PushT one; the loss was summed over the 128 dims.
- Not a proof of an exact copy. The paper publishes no code, no first-person path rho, no learning rate for first-person and no
  loss scale. The x 0.1 weight was chosen after seeing the result of weight 10. Wall patterns are drawn at random in the
  paper's style, driving speed was read off the authors' Large tour video, and planning success (their main score, 92.9%)
  was NOT tested. Runs 2 -> 3 and 3 -> 4 change several things at once. Our drive stays near the corridor middle, which by
  itself makes the map thinner. One seed each.

## Afternoon 2: "where" = a Slow SVReg head on DINOv2, "what" = DINOv2 itself (Large with objects)

No SIGReg, no split, no KL. Where: the lab's projector on DINOv2 patch tokens, D = 128. What: the frozen CLS token.

| | {" | ".join("where, weight " + k.split("lam")[1] for k in WH)} | what: raw DINOv2 CLS |
|---|{"---|" * (len(WH) + 1)}
{wrow("xy R2", "xy_r2", f"{DW['xy_r2']:.3f}")}
{wrow("path rho", "geodesic_rho", "-")}
{wrow("map score", "map_score", "-")}
{wrow("effective dimension", "PR", "-")}
{wrow("ball / block, linear balanced accuracy (chance 0.5)", "cue_linear_balanced_acc", f"{DW['cue_linear_balanced_acc']:.3f}")}
{wrow("food AUC, linear", "food_auc_linear", f"{DW['food_auc_linear']:.4f}")}

- **The what needs no training**: k-means without labels separates ball and block perfectly (purity {DW['cue_purity_kmeans_no_labels']:.2f}, {DW and J("results/pointmaze_ego/split/dino_what.json")["n_looks_val"]} val looks).
- **In the matched world too**: 2-means on raw DINOv2 CLS separates ball and block with purity {DM["purity_2means_no_labels"]:.2f} (chance {DM["chance"]:.2f}; {DM["n_ball"]} ball and
  {DM["n_block"]} block looks, Large, no training, no labels). Few looks, and only two objects that differ in shape and colour.
- **Where head on the matched Medium = run 6 above**: trained on the same 20k frames as run 5, it also gives a thin branching map
  (`theirs_dino_lam1_pca.png`), slightly below the ResNet from scratch, in about 5 minutes. It has not been trained or tested
  with objects in the matched world, so "where ignores the objects" is only shown on the old Large data.
- The where head mostly drops ball / block but still knows about eating. Raw DINOv2 also carries part of the position.
- where_lam1 had slow weight 1, not 0.01 (the slow term was rescaled after it ran).
- The table above uses the OLD Large walls, camera and driving.

"""
NEW = f"""## Morning summary (single seed each)

| model | gate | map in z_sv | cue (ball / block) | halves separate? |
|---|---|---|---|---|
| A. DINOv2 summary + proprio, MLP head | failed at 10, 30, 100 | no, a ring of headings | in both halves | no |
| B. lab's head on DINOv2 patch tokens, image only | **passed at 10**, trained to 50k | **yes** | lost from both | no |
| C. paper's encoder from scratch + KL | failed at 10, 30, 100 | partly | mostly in z_sig at 10 and 30 | partly |

## B and C: numbers

B = `train_split_lab.py`: the lab's GlobalProjector (its code, random weights), same loss as A, no KL.
C = `train_split_paper.py`: the Medium recipe of arXiv 2611.35007 (ResNet from scratch, D 128, batch 32, encoder lr 1e-3),
split 64 / 64, plus 0.1 * Gaussian KL( p(sv, sig) || p(sv) p(sig) ). Neither gets proprio. None uses a top-k floor.

| | B lab head, sv10 | C paper + KL, sv10 | C, sv30 | C, sv100 |
|---|---|---|---|---|
| step of the final checks | {" | ".join(f"{X[q]['step']:,}" for q in N)} |
{g4("gate at 10k: xy R2 (needed 0.85)", "xy_r2_sv")}
{g4("gate at 10k: path rho (needed 0.5)", "path_rho_sv")}
{r4("xy R2 from z_sv", "map", "xy_r2_sv")}
{r4("xy R2 from z_sig (leak)", "leaks", "xy_r2_sig")}
{r4("path rho from z_sv", "map", "path_rho_sv")}
{r4("path rho from z_sig", "leaks", "path_rho_sig")}
{r4("participation ratio z_sv", "dims", "PR_sv", d=1)}
{r4("participation ratio z_sig", "dims", "PR_sig", d=1)}
{r4("food AUC from z_sig, linear", "food", "auc_sig_linear")}
{r4("food AUC from z_sv, linear (leak)", "food", "auc_sv_linear")}
{r4("cue from z_sig, linear balanced accuracy (chance 0.5)", "cue", "linear_balanced_acc_sig")}
{r4("cue from z_sv, linear balanced accuracy (leak)", "leaks", "cue_linear_balanced_acc_sv")}
{r4("cue purity, k-means on z_sig", "cue", "purity_sig")}
{r4("cue purity, chance", "cue", "chance_purity")}
{r4("Gaussian MI(z_sv, z_sig), nats", "mi", "gaussian_nats", d=1)}
{r4("same, with the smoothing used in training", "mi", "nats_with_training_ridge", d=1)}
{r4("MI floor, episodes swapped", "mi", "swapped_episodes_mean", d=2)}

- **B is the first real map**: PC1 and PC2 of z_sv are explained {100 * X['lab_sv10']['top_pcs_sv'][0]['by_cell']:.0f}% and {100 * X['lab_sv10']['top_pcs_sv'][1]['by_cell']:.0f}% by the maze cell and {100 * X['lab_sv10']['top_pcs_sv'][0]['by_heading16']:.0f}% each by heading. But the cue is
  close to unreadable from both halves, and z_sig holds position as well as z_sv does.
- A -> B changed two things at once (head + finer image tokens, and no proprio), so the cause of the gain is not isolated.
- **In C the cue leans to z_sig** at weights 10 and 30, not at 100. There is no run of C without the KL, so this cannot be
  credited to the KL.
- **The KL term did not do its job.** At the end of training it read {kl_end['paperkl_sv10']:.1f} / {kl_end['paperkl_sv30']:.1f} / {kl_end['paperkl_sv100']:.1f} nats, while the halves still share the
  amounts in the table. Two faults of this implementation: a 1e-3 smoothing hides near-copies, and (likely) the running
  average over batches blurs the dependence while the latent moves. C is therefore not a fair test of the KL idea.
- C stopped at the 10k gate; the paper trains 20k steps. The paper has no Large maze and no objects, and does not give the
  encoder's widths or stem (the repo's were used).
- MI values of B (2 x 192 dims) and C (2 x 64 dims) are not directly comparable. k-means finds the cue in none of them.

# A. The first run: DINOv2 summary + proprio with the MLP head

"""
md = f"""# Split (SV map half + SIG event half), first-person PointMaze Large, 14 Dec 2026

{LATE}{NEW}**Negative: all three SVReg weights (10, 30, 100) failed the 10k-step gate, so no run of A went to 50k steps.**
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

- Code, in `experiments/pointmaze_ego/`: A `train_split.py`, `eval_split.py`, `diagnose_split.py`; B `encode_patches.py`,
  `train_split_lab.py`; C `train_split_paper.py`; B and C checks `eval_split_lab.py`; this file `write_split_report.py`
- Numbers, PCA maps and logs: `results/pointmaze_ego/split/`
- Checkpoints, fp16 (`checkpoints/pointmaze_split/`; split_sv100, lab_sv10, paperkl_sv10, theirs_slow_lam1, theirs_dino_lam1, theirs_dino_mix_lam1 and where_lam1 are in git,
  the others are on the lab PC only). Steps: lab_sv10 50,000; split_* and paperkl_* 10,000; theirs_* 20,000; where_lam1 25,000:

| file | MB | SHA-256 |
|---|---|---|
""" + "".join(f"| {l}_fp16.pt | {mb:.1f} | `{h}` |\n" for l, mb, h in ck)
(R / "results/paper/split.md").write_text(md, encoding="utf-8")
print(md)
