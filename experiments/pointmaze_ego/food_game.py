"""The cue and food game (Friston's T-maze) in first-person PointMaze Medium, seen through frozen DINOv2. 14 Dec 2026.

Places: H (start, middle corridor), C (cue, top-left room), A and B (arms, right side). Each trial the food is in A or B.
At C stands a ball if it is in A, a block if it is in B. The agent has two moves per trial: look at the cue, then an arm.

WHAT  = raw DINOv2 CLS, nothing trained. Cue: 2-means on --looks unlabeled looks; the group is the cue outcome, and System 2
        has to learn which group means which arm from the food it gets. Food: is the view nearer to remembered eating views or
        to remembered walking views (bank: the Large maze with objects, another maze)?
WHERE = the Slow SVReg head on DINOv2 (theirs_dino_mix_lam1; 20k smooth + 20k turning Medium frames, no object). Position and heading
        = the 5 nearest of those training views plus --ref-views views in random directions of the empty maze (the poses of
        these views are the labels of this readout; the head is not retrained). A Bayes filter
        joins this with the agent's own motor commands (dead reckoning); if nothing nearby fits for 6 views it looks anywhere. The agent steers, and decides where it has arrived, from this estimate only.
S1    = scripted: follows the shortest cell path (the maze graph is given). Two short reflexes use the simulator's positions:
        facing the cue at C, and the last step to the feeding spot of an arm (done the same way whether food is there or not).
S2    = system2/friston_games/tmaze.py, cue meaning learned (learn_soph).

python experiments/pointmaze_ego/food_game.py --games 8 --trials 16
-> results/pointmaze_ego/food_game/results.json, game1.mp4
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw

import experiments.pointmaze_ego.train_paper_alone as A
from envs.pointmaze_ego.world import MAX_V, MAX_W, EgoMaze
from experiments.friston_games.run_agents import TMAZE
from experiments.mouse.encode_dino import features, load_dino
from experiments.pointmaze_ego.collect import steer
from experiments.pointmaze_ego.eval_split import kmeans2
from system2.friston_games import tmaze

PLACES = "HCAB"
CELLS = [(3, 3), (1, 1), (1, 6), (5, 6)]
SIDES = {2: np.array([0.0, 1.0]), 3: np.array([0.0, 1.0])}       # the feeding spot of each arm is 0.3 m from its cell's centre, this way


def hide_food():
    """15 Dec: arms in two cells that cannot be seen from anywhere in H (check_hidden_food.py), both 6 cells from H; the cheese
    stands against the wall below, turned so that the agent meets the same side of it as before."""
    CELLS[2:], SIDES[2], SIDES[3] = [(6, 2), (6, 6)], np.array([1.0, 0.0]), np.array([1.0, 0.0])


def cue_low():
    """15 Dec, Fateh: cue in the lower left corner; arm A = the top left room (the old cue place), cheese against its left wall, which
    the agent faces when it comes in; arm B as before. (Walks to the old arm A failed with the 128-d and the 384-d head.)"""
    CELLS[1], CELLS[2], SIDES[2] = (6, 1), (1, 1), np.array([0.0, -1.0])


LAYOUTS = {"14dec": lambda: None, "hidden": hide_food, "cue_low": cue_low}


wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


class Eyes:
    def __init__(self, head="theirs_dino_mix_lam1", food_data="theirs_large_val", celebrate=True, flag=False):
        self.dino = load_dino("cuda")
        st = torch.load(ROOT / f"checkpoints/pointmaze_split/{head}.pt", map_location="cuda", weights_only=False)
        A.set_dim(st["args"].get("dim", 128))
        self.pixels = not st["args"].get("impl", "ours").startswith("dino")     # 15 Dec: a ResNet head reads the picture itself, not DINOv2 patches
        self.head = A.KINDS[st["args"].get("impl", "ours")](st["args"]["method"]).cuda()
        self.head.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st["model"].items()})
        self.head.eval()
        bank_f = ROOT / f"checkpoints/pointmaze_split/{head}_bank.npz"
        if bank_f.exists():                                      # 16 Dec: reference views saved with the head, so its train set isn't needed here
            b = np.load(bank_f)
            self.bank, self.bxy, self.byaw = torch.from_numpy(b["bank"]).float().cuda(), b["xy"], b["yaw"]
        else:
            tr = (A.Frames if self.pixels else A.Tokens)(st["args"]["train"])     # the reference views are the views the head was trained on
            self.bank = A.lab.encode_eps(self.head, tr, range(tr.n)).reshape(-1, A.D)
            self.bxy, self.byaw = tr.xy.reshape(-1, 2), tr.yaw.reshape(-1)
        self.head.eval()
        d = ROOT / "data/pointmaze_ego" / food_data
        import h5py
        meta = json.load(open(d / "dino_s14_g2.json"))
        ph, ea, fd, vis = (np.concatenate([h5py.File(d / s, "r")[k][:n] for s, n in zip(meta["shards"], meta["sizes"])])
                           for k in ("eat_phase", "eating", "food_dist", "visible"))
        F = np.load(d / "dino_s14_g2.npy", mmap_mode="r")[:, :384].astype(np.float32)
        if celebrate:                                            # 14 Dec: food = the celebration scene
            eat, walk = (ea > 0) & (ph > 0.15), ea == 0
        elif flag:                                               # food = the flag is up over the cheese
            eat, walk = (ea > 0) & (ph >= 0.2), ea == 0
        else:                                                    # no celebration: food = the cheese close in front (before and while
            near = (fd < 0.45) & (vis[:, 2] > 0)                 # it is eaten); walking views with the cheese near are in neither bank
            eat, walk = near & (ph < 0.6), (ea == 0) & ~((fd < 1.2) & (vis[:, 2] > 0))
        self.eat = torch.from_numpy(F[eat]).cuda()
        self.walk = torch.from_numpy(F[walk][::2]).cuda()

    @torch.no_grad()
    def latent(self, ims):
        if self.pixels:
            with torch.autocast("cuda", torch.bfloat16):
                return self.head.encode(torch.from_numpy(ims).cuda().float()).float()
        x = torch.from_numpy(ims).cuda().permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda", torch.bfloat16):
            tok = self.dino.forward_features(TF.resize((x - 0.5) / 0.5, [196, 196], antialias=True))["x_norm_patchtokens"]
            return self.head.encode(tok.float()).float()

    def add_reference_views(self, env, n, seed=7):
        """the smooth training drive only looks along corridors; add views from random places in random directions (empty
        maze). The head is NOT retrained, only the memory of reference views grows."""
        import mujoco
        rng, Z, P, Y = np.random.default_rng(seed), [], [], []
        env.reset(seed=0, obj_seed=0, present=[False] * 3)
        for i in range(0, n, 256):
            p = np.stack([env.centre(env.free[rng.integers(len(env.free))]) + rng.uniform(-0.39, 0.39, 2) for _ in range(256)])
            y, ims = rng.uniform(-np.pi, np.pi, 256), []
            for q, a in zip(p, y):
                env.data.qpos[:], env.data.qvel[:] = [*q, a], 0
                mujoco.mj_forward(env.model, env.data)
                ims.append(env.render())
            Z.append(self.latent(np.stack(ims)))
            P.append(p)
            Y.append(y)
        self.bank = torch.cat([self.bank] + Z)
        self.bxy, self.byaw = np.concatenate([self.bxy] + P), np.concatenate([self.byaw] + Y)
        q = torch.cdist(self.bank[::200], self.bank).topk(6, largest=False)[0][:, 1:]
        self.scale = float(q.mean())                             # typical latent distance between neighbouring views

    @torch.no_grad()
    def where(self, im, p, h=None, sp=0.25, sh=0.4):
        """Bayes filter step: how much each reference view looks like this one x how far it is from the predicted pose (p, h).
        -> position, heading, and how much better the best view anywhere in the maze fits (> 0 = maybe lost)."""
        z = self.latent(im[None])
        self.last_z = z[0]
        d = torch.cdist(z, self.bank)[0].cpu().numpy()
        cost = (d / self.scale) ** 2 / 2 + ((self.bxy - p) ** 2).sum(1) / (2 * sp ** 2)
        if h is not None:
            cost = cost + wrap(self.byaw - h) ** 2 / (2 * sh ** 2)
        i = np.argpartition(cost, 8)[:8]
        w = np.exp(-(cost[i] - cost[i].min()))
        w = w / w.sum()
        return w @ self.bxy[i], float(np.arctan2(w @ np.sin(self.byaw[i]), w @ np.cos(self.byaw[i]))), float((d[i] @ w - d.min()) / self.scale)
    def what(self, ims):
        return features(self.dino, np.ascontiguousarray(np.stack(ims)), "cuda")[:, :384]

    def food_score(self, ims):
        f = self.what(ims)
        return (torch.cdist(f, self.walk).min(1)[0] - torch.cdist(f, self.eat).min(1)[0]).cpu().numpy()


class Walker:
    def __init__(self, eyes, seed, record=False, cue_b="block", celebrate=True, flag=False):
        self.eyes, self.env, self.rng = eyes, EgoMaze(maze="medium", walls="paper", cue_b=cue_b, celebrate=celebrate, flag=flag), np.random.default_rng(seed)
        self.centres, self.film, self.record, self.err, self.walks = None, [], record, [], []
        self.rec, self.trial, self.driver = [], 0, "reflex"      # rec: one row per film frame, see save_latents
        e = self.env
        self.spots = {k: e.centre(CELLS[k]) + 0.3 * SIDES[k] for k in (2, 3)}

    # the steering code asks for these: answers come from the where head
    def xy(self):
        return self.p.copy()

    def yaw(self):
        return self.h

    def __getattr__(self, k):                                   # maze graph
        if k in ("cell_of", "path", "centre", "bfs"):
            return getattr(self.env, k)
        raise AttributeError(k)

    def new_trial(self, ctx):
        e = self.env
        self.ctx, self.last, self.cue = ctx, {}, {}
        e.reset(seed=int(self.rng.integers(1 << 30)), obj_seed=int(self.rng.integers(1 << 30)), start=CELLS[0],
                present=[ctx == 0, ctx == 1, True], cells={ctx: CELLS[1], 2: CELLS[2 + ctx]})
        e._put(ctx, e.centre(CELLS[1]))
        e._put(2, self.spots[2 + ctx])
        side = SIDES[2 + ctx]
        turn = (np.arctan2(side[1], side[0]) - np.pi / 2) / 2
        e.data.mocap_quat[e.obj_mocap[2]] = [np.cos(turn), 0, 0, np.sin(turn)]
        import mujoco
        mujoco.mj_forward(e.model, e.data)                       # so that the first view already shows the objects where they are
        self.p, self.h, _ = self.eyes.where(e.render(), e.centre(CELLS[0]))     # a trial starts at H: the agent knows that
        self.lost, self.note = 0, ""

    def step(self, a):
        """one model frame = 5 env steps with dead reckoning, then look"""
        e = self.env
        for _ in range(5):
            act = a() if callable(a) else a
            act = np.clip(act, -1, 1)
            e.step(act)
            self.h = wrap(self.h + act[1] * MAX_W * 0.05)
            q = self.p + act[0] * MAX_V * 0.05 * np.array([np.cos(self.h), np.sin(self.h)])
            if not e.wall[tuple(np.clip(np.rint(q - 1).astype(int), 0, 7))]:            # it knows it cannot enter a wall
                self.p = q
        im = e.render()
        self.p, self.h, worse = self.eyes.where(im, self.p, self.h)
        self.lost = self.lost + 1 if worse > 4 else 0
        if self.lost >= 6:                                       # nothing nearby fits for 6 views: look anywhere
            self.p, self.h, _ = self.eyes.where(im, self.p, None, sp=50.0)
            self.lost = 0
        self.err.append(float(np.linalg.norm(self.p - e.xy())))
        if self.record:
            self.film.append((im, e.xy(), self.p.copy(), self.note, self.ctx))
            self.rec.append(dict(geometry=self.eyes.last_z.cpu().numpy(), xy=e.xy(), yaw=e.yaw(), believed_xy=self.p.copy(), believed_yaw=self.h,
                                 action=np.asarray(act, float), trial=self.trial, ctx=self.ctx, eating=e.eat_t >= 0, driver=self.driver,
                                 note=self.note))
        return im

    def save_latents(self, path):
        """game 1, one row per frame of game1.mp4: the geometry latent the agent steered by, and raw DINOv2 (CLS, and the 2 x 2 grid of
        pooled patches) of the same picture. driver: who chose the move (model / scripted = the walk, reflex = simulator pose, still = no move).
        bank_*: 4,000 reference views of the empty maze, to draw the map the game runs on."""
        f = torch.cat([features(self.eyes.dino, np.ascontiguousarray(np.stack([x[0] for x in self.film[i:i + 256]])), "cuda")
                       for i in range(0, len(self.film), 256)]).cpu().numpy()
        col = {k: np.stack([r[k] for r in self.rec]) for k in self.rec[0]}
        i = np.sort(np.random.default_rng(0).permutation(len(self.eyes.bank))[:4000])
        np.savez_compressed(path, dino_cls=f[:, :384].astype(np.float16), dino_grid=f[:, 384:].astype(np.float16),
                            bank_geometry=self.eyes.bank[torch.from_numpy(i).cuda()].cpu().numpy().astype(np.float16), bank_xy=self.eyes.bxy[i].astype(np.float32),
                            bank_yaw=self.eyes.byaw[i].astype(np.float32), places=np.array(list(PLACES)), place_xy=np.stack([self.env.centre(c) for c in CELLS]),
                            wall=self.env.wall, **{k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in col.items()})

    def place(self, xy):
        d = [np.linalg.norm(xy - self.env.centre(c)) for c in CELLS]
        return int(np.argmin(d)) if min(d) < 0.75 else None

    def turn_to(self, target, n=12):                             # reflex (simulator pose)
        ims = []
        for _ in range(n):
            if abs(wrap(np.arctan2(*(target - self.env.xy())[::-1]) - self.env.yaw())) < 0.08:
                break
            ims.append(self.step(lambda: np.array([0.0, np.clip(1.5 * wrap(np.arctan2(*(target - self.env.xy())[::-1]) - self.env.yaw()), -0.45, 0.45)])))
        return ims

    def step_up(self, s):                                        # reflex (simulator pose)
        ims = self.turn_to(s)
        for _ in range(8):
            if np.linalg.norm(s - self.env.xy()) < 0.25 or self.env.eat_t >= 0:
                break
            ims.append(self.step(np.array([0.2, 0.0])))
        return ims

    def look(self):
        self.turn_to(self.env.centre(CELLS[1]))
        return self.eyes.what([self.step(np.zeros(2)) for _ in range(5)]).mean(0).cpu().numpy()

    def move(self, tgt):
        """scripted steering; food_game_plan.py replaces this with the trained predictor"""
        def act():
            a, _ = steer(self, tgt)
            return np.array([0.45 * a[0], 0.45 * a[1]])
        self.driver = "scripted"
        return self.step(act)

    show_on = False                                              # food_game_plan.py --show

    def arrived(self, dst):
        return False

    def walk(self, src, dst):
        e, tgt = self.env, self.env.centre(CELLS[dst])
        self.note, stop = f"System 2: go to {PLACES[dst]}", 0.6 if dst == 1 else 0.2
        n, seen = 0, []                                          # seen: the views on the way in, close to the arm
        for n in range(200):
            if self.arrived(dst) or np.linalg.norm(self.p - tgt) < stop:
                break

            im = self.move(tgt)
            if dst in (2, 3) and np.linalg.norm(self.p - tgt) < 1.0:
                seen.append(im)
        self.driver = "reflex"
        got = dst if self.arrived(dst) else self.place(self.p)
        true = dst if self.arrived(dst) else self.place(e.xy())
        self.walks.append(dict(src=PLACES[src], to=PLACES[dst], frames=n, believed=got, true=true))
        got = src if got is None else got
        if got == 1 and self.centres is not None:
            z = (self.look() - self.mu) / self.sd
            g = int(((self.centres - z) ** 2).sum(1).argmin())
            self.cue = dict(group=g, truth=self.ctx)
            self.note = f"DINO: cue group {g + 1}"
            self.step(np.zeros(2))
        if got in (2, 3):
            s = self.spots[got]                                  # reflex: step up to the feeding spot, baited or not
            ims = (seen if got == dst else []) + self.step_up(s)     # it may already eat while it walks in
            self.note = f"watching at {PLACES[got]}"
            self.driver = "still"
            ims += [self.step(np.zeros(2)) for _ in range(10)]
            sc = self.eyes.food_score(ims)
            if self.env.flag and not self.show_on and (sc > 0).sum() < 3:             # it saw no flag: one more try, in a baited and in an empty arm alike
                ims += self.step_up(s)
                self.driver = "still"
                ims += [self.step(np.zeros(2)) for _ in range(10)]
                sc = self.eyes.food_score(ims)
            self.last = dict(frames=int((sc > 0).sum()), food=bool((sc > 0).sum() >= 3), truth_ate=bool(e.meals > 0),
                             gap=float(np.linalg.norm(s - e.xy())))
            self.note = f"DINO: {'FOOD' if self.last['food'] else 'no food'}"
            for _ in range(2):
                self.step(np.zeros(2))
            self.driver = "reflex"
        return got

    def learn_cue_groups(self, n):
        looks, truth = [], []
        for _ in range(n):
            self.new_trial(int(self.rng.integers(2)))
            self.walk(0, 1)
            looks.append(self.look())
            truth.append(self.ctx)
        X, t = np.stack(looks), np.array(truth)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        k = kmeans2(X)
        self.centres = np.stack([X[k == j].mean(0) for j in (0, 1)])
        return float(max((k == t).mean(), (k != t).mean())), t.tolist()

    def video(self, path):
        import imageio
        e, S, out, trail = self.env, 28, [], []
        base = Image.new("RGB", (224, 224), (235, 235, 235))
        d = ImageDraw.Draw(base)
        px = lambda q: (q[1] * S - S / 2, q[0] * S - S / 2)
        for r, c in np.argwhere(e.wall):
            d.rectangle([c * S, r * S, c * S + S - 1, r * S + S - 1], fill=(60, 60, 60))
        for nm, c in zip(PLACES, CELLS):
            x, y = px(e.centre(c))
            d.text((x - 3, y - 6), nm, fill=(120, 120, 120))
        for im, xy, p, note, ctx in self.film:
            trail = trail[-40:] + [p]
            m = base.copy()
            d = ImageDraw.Draw(m)
            x, y = px(self.spots[2 + ctx])
            d.polygon([(x - 5, y + 4), (x + 5, y + 4), (x - 5, y - 5)], fill=(230, 190, 0))
            for q in trail:
                x, y = px(q)
                d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(200, 60, 60))
            x, y = px(xy)
            d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(0, 0, 0))
            x, y = px(p)
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(220, 30, 30))
            f = Image.new("RGB", (448, 240), "white")
            f.paste(Image.fromarray(im), (0, 16))
            f.paste(m, (224, 16))
            ImageDraw.Draw(f).text((4, 2), note + "      (red = where it thinks it is, circle = where it is)", fill="black")
            out.append(np.asarray(f))
        imageio.mimsave(path, out, fps=12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--first-game", type=int, default=0, help="number of the first game (0 = game 1); seeds follow the game number")
    ap.add_argument("--trials", type=int, default=16)
    ap.add_argument("--looks", type=int, default=12)
    ap.add_argument("--block", default="violet", choices=("violet", "white", "pyramid", "column"), help="cue B: violet block, white block, white pyramid or white column")
    ap.add_argument("--ref-views", type=int, default=30000)
    ap.add_argument("--cond", default="learn_soph")
    ap.add_argument("--head", default="theirs_dino_mix_lam1", help="checkpoints/pointmaze_split/<head>.pt")
    ap.add_argument("--no-celebrate", action="store_true", help="eating only shrinks the food; food is then read from views of the cheese")
    ap.add_argument("--flag", action="store_true", help="cheese with holes; a small flag rises out of it while it is eaten (no flashing scene)")
    ap.add_argument("--hide-food", action="store_true", help="arms that cannot be seen from H")
    ap.add_argument("--assist", action="store_true", help="food_game_plan.py: at the cue and in an arm the game (simulator pose) only turns the agent to the object; every step forward stays planned")
    ap.add_argument("--show", action="store_true", help="food_game_plan.py: within 0.7 m of the cue or a feeding spot the agent stops and the game shows it the place up close")
    ap.add_argument("--layout", default="14dec", choices=tuple(LAYOUTS), help="where the cue and the arms are")
    ap.add_argument("--food-data", default="theirs_large_val", help="the views food and walking are compared with")
    ap.add_argument("--out", default="results/pointmaze_ego/food_game")
    a = ap.parse_args()
    a.no_celebrate = a.no_celebrate or a.flag
    LAYOUTS["hidden" if a.hide_food else a.layout]()
    from experiments.pointmaze_ego.check_hidden_food import seen_share
    seen = {PLACES[k]: seen_share(tuple(np.array(CELLS[k]) + 0.3 * SIDES[k]), CELLS[0], (0.15, 0.15)) for k in (2, 3)}
    print("share of the places in H from which the cheese can be seen:", seen, flush=True)
    assert not a.hide_food or max(seen.values()) == 0
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    eyes, t0 = Eyes(a.head, a.food_data, not a.no_celebrate, a.flag), time.time()
    w = Walker(eyes, 0, cue_b=a.block if a.block in ("pyramid", "column") else "block", celebrate=not a.no_celebrate, flag=a.flag)
    if a.block == "white":                                       # violet is also a wall colour
        g = w.env.obj_geoms[1]
        w.env.model.geom_rgba[g, :3] = 1.0
        w.env._base[2][g, :3] = 1.0                              # the look that is restored after eating
    eyes.add_reference_views(w.env, a.ref_views)
    res = dict(args=vars(a), cells=dict(zip(PLACES, CELLS)), cheese_seen_from_H=seen, eating_bank=len(eyes.eat), walking_bank=len(eyes.walk), games=[])
    res["cue_grouping_purity"], truth = w.learn_cue_groups(a.looks)
    print(f"cue: 2 groups from {a.looks} unlabeled looks ({sum(1 - np.array(truth))} ball, {sum(truth)} block), purity {res['cue_grouping_purity']:.2f}  "
          f"{time.time() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(123)
    test = []
    for _ in range(12):                                          # the food sense alone
        w.new_trial(int(rng.integers(2)))
        w.walk(0, 2 + int(rng.integers(2)))
        test.append(dict(w.last))
    res["food_sense_test"] = dict(visits=sum(bool(x) for x in test), ate=sum(x.get("truth_ate", False) for x in test),
                                  correct=sum(x["food"] == x["truth_ate"] for x in test if x))
    print("   ", [(x.get("frames"), x.get("truth_ate"), round(x.get("gap", 9), 2)) for x in test])
    print("food sense alone:", res["food_sense_test"], f"{time.time() - t0:.0f} s", flush=True)
    tmaze.world_outcome = lambda place, ctx, r, p_reward=0.98: (1 + w.cue["group"] if place == tmaze.C else 0,
                                                                 (1 if w.last.get("food") else 2) if place in tmaze.ARMS else 0)
    for g in range(a.first_game, a.first_game + a.games):
        wr = np.random.default_rng(1000 + g)
        agent = tmaze.build(rng=np.random.default_rng(5000 + g), **TMAZE[a.cond])
        w.record, w.film, w.rec, trials = True, [], [], []       # 15 Dec: every game is filmed, not only the first
        for t in range(a.trials):
            ctx = int(wr.integers(2))
            w.trial = t + 1
            w.new_trial(ctx)
            r = tmaze.play_trial(agent, w, ctx, wr)
            trials.append(dict(trial=t + 1, ctx=ctx, path="H" + "".join(PLACES[s["arrived"]] for s in r["steps"]), cue_first=r["cue_first"],
                               ate=w.last.get("truth_ate", False), sensed=w.last.get("food"), cue=w.cue, arm_correct=bool(r["arm_correct"]),
                               cue_counts=r["cue_counts"]))
        res["games"].append(trials)
        print(f"game {g + 1}: food {sum(x['ate'] for x in trials)}/{a.trials}  " + " ".join(("*" if x["ate"] else ".") + x["path"] for x in trials)
              + f"  {time.time() - t0:.0f} s", flush=True)
        w.video(out / f"game{g + 1}.mp4")
        w.save_latents(out / f"game{g + 1}_latents.npz")
        al = [x for q in res["games"] for x in q]
        cue = [x for x in al if x["cue"]]
        res["summary"] = dict(
            food_by_trial=[float(np.mean([q[t]["ate"] for q in res["games"]])) for t in range(a.trials)],
            food_first_half=float(np.mean([x["ate"] for x in al if x["trial"] <= a.trials // 2])),
            food_second_half=float(np.mean([x["ate"] for x in al if x["trial"] > a.trials // 2])), food_all=float(np.mean([x["ate"] for x in al])),
            cue_first_second_half=float(np.mean([x["cue_first"] for x in al if x["trial"] > a.trials // 2])),
            food_after_cue_second_half=float(np.mean([x["ate"] for x in al if x["trial"] > a.trials // 2 and x["cue_first"]] or [np.nan])),
            food_sense_agrees=float(np.mean([x["sensed"] == x["ate"] for x in al if x["sensed"] is not None])), arm_visits=sum(x["sensed"] is not None for x in al),
            cue_reads=len(cue), cue_consistent=float(max(np.mean([x["cue"]["group"] == x["cue"]["truth"] for x in cue] or [0]), np.mean([x["cue"]["group"] != x["cue"]["truth"] for x in cue] or [0]))),
            walks=len(w.walks), walks_reached_goal=float(np.mean([x["true"] is not None and PLACES[x["true"]] == x["to"] for x in w.walks])),
            place_belief_right=float(np.mean([x["believed"] == x["true"] for x in w.walks])),
            where_error_median_m=float(np.median(w.err)), where_error_95pct_m=float(np.percentile(w.err, 95)))
        (out / "results.json").write_text(json.dumps(res, indent=1))
    print("SUMMARY", json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
