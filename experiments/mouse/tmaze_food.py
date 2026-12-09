"""T-maze food test (9 Dec 2026): System 2 plays Friston's T-maze with the mouse; "food found" comes from the latent.

User's design: DINO (mouse level 1, l1_a_top64) is trained on 1 M maze transitions in which eating looks like a
celebration (party lights, colour flash, confetti). In the T-maze, System 2 is NOT told by a game master whether there
was food: after the mouse reaches an arm, it watches the next frames through the frozen encoder and decides
"food" if the latent comes near a remembered eating state:
    score(z) = min_i ||z - z_walk,i|| - min_j ||z - z_food,j||      (> 0: closer to eating than to any walking)
    food  <=>  at least --min-frac of the frames in the watch window have score > 0
Memory banks: latents of eating frames (eat phase > 0.15) and walking frames from the MAZE training data, never from
the T-maze (the T-maze is a new place for the model). The env's own `eating` flag is logged only to score the sensor.

System 1 here = a scripted path-follower (BFS over the T-maze cells), as the PerfectWalker of the games: the test is
about the food signal, not about walking. The cue is still given as a symbol at C (as in the 8 Dec games).

Phase 1 (sensor test): walks H -> A and H -> B, food in a random arm; accuracy of the food decision.
Phase 2 (games): tmaze.play_trial with the cue-known agent; outcomes: cue (symbol) + food (from the latent).

python experiments/mouse/tmaze_food.py --test-walks 20 --trials 8 --out results/mouse/tmaze_food
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from envs.mouse.world import MouseWorld
from experiments.mouse.collect import nav_action
from experiments.mouse.encode_dino import features, load_dino
from experiments.mouse.train_mouse_l1 import MouseL1, encode_all, load_split
from experiments.friston_games.run_agents import TMAZE, tmaze_ctx
from system2.friston_games import tmaze

PLACES = "HCAB"
CUE_RGB = {0: (1.0, 0.65, 0.05), 1: (0.6, 0.2, 0.95)}       # amber = food in A, violet = food in B


class FoodSense:
    """Frozen DINOv2 + level-1 head -> z; food score against eating / walking memory banks from the maze data."""

    def __init__(self, ckpt, data="data/mouse/maze0_train", n_food=20000, n_walk=60000, dv="cuda", seed=0):
        self.dv = dv
        self.dino = load_dino(dv)
        self.model = MouseL1().to(dv)
        self.model.load_state_dict(torch.load(ROOT / ckpt, map_location=dv)["model"])
        self.model.eval()
        tr = load_split(data, dv)
        rng = np.random.default_rng(seed)
        eat = np.where((tr["np"]["eating"] > 0) & (tr["np"]["eat_phase"] > 0.15))[0]
        walk = np.where(tr["np"]["eating"] == 0)[0]
        ie = torch.from_numpy(rng.choice(eat, min(n_food, len(eat)), replace=False)).to(dv)
        iw = torch.from_numpy(rng.choice(walk, min(n_walk, len(walk)), replace=False)).to(dv)
        self.bank_food = encode_all(self.model, tr, ie).float()
        self.bank_walk = encode_all(self.model, tr, iw).float()
        del tr
        torch.cuda.empty_cache()

    @torch.no_grad()
    def score(self, frames, proprio):
        """frames: uint8 (N, 224, 224, 3); proprio (N, 6) -> scores (N,) (> 0: closer to eating)."""
        f = features(self.dino, np.ascontiguousarray(frames), self.dv)
        z = self.model.encode(f, torch.as_tensor(np.asarray(proprio), device=self.dv, dtype=torch.float32)).float()
        dw = torch.cdist(z, self.bank_walk).min(1).values
        df = torch.cdist(z, self.bank_food).min(1).values
        return (dw - df).cpu().numpy()


class MouseTWalker:
    """Walks the mouse between H, C, A, B of the T-maze; after reaching an arm it watches and senses food."""

    def __init__(self, sense, watch=30, min_frac=0.3, cap=600, seed=0):
        self.env = MouseWorld(layout="tmaze", seed=0, views=(), n_food=1)
        self.cells = [self.env.lay.places[k] for k in PLACES]
        self.sense, self.watch, self.min_frac, self.cap = sense, watch, min_frac, cap
        self.rng = np.random.default_rng(seed)
        self.frames, self.notes, self.last = [], [], {}

    def new_trial(self, ctx):
        e = self.env
        e.reset(seed=int(self.rng.integers(1 << 30)), start=self.cells[0], yaw=np.pi / 2,
                food=[e.lay.centre(*self.cells[2 if ctx == 0 else 3])])
        e.set_cue(CUE_RGB[ctx])
        e.place_food(0, e.lay.centre(*self.cells[2 if ctx == 0 else 3]))
        self.place, self.frames, self.notes, self.last = 0, [], [], {}

    def _record(self, note):
        e = self.env
        self.frames.append((e.render("ego"), e.render("chase"), note))

    def place_of(self, xy):
        d = [np.linalg.norm(xy - self.env.lay.centre(*c)) for c in self.cells]
        k = int(np.argmin(d))
        return k if d[k] < 0.45 else None

    def walk(self, src, dst):
        e = self.env
        tgt = e.lay.centre(*self.cells[dst])
        for t in range(self.cap):
            if np.linalg.norm(e.mouse_xy() - tgt) < 0.15 or e.eat_t >= 0:
                break
            e.step(nav_action(e, tgt))
            if t % 2 == 0:
                self._record(f"go to {PLACES[dst]}")
        arrived = self.place_of(e.mouse_xy())
        arrived = src if arrived is None else arrived
        if arrived in (2, 3):                          # an arm: stop, watch, sense
            frames, prop, ate = [], [], False
            for t in range(self.watch):
                ate |= e.eat_t >= 0
                frames.append(e.render("ego")); prop.append(e.proprio())
                e.step([0.0, 0.0])
            s = self.sense.score(np.stack(frames), np.stack(prop))
            frac = float((s > 0).mean())
            food = frac >= self.min_frac
            self.last = dict(score_max=float(s.max()), score_mean=float(s.mean()), frac=frac, food=bool(food),
                             truth_ate=bool(ate), scores=[round(float(x), 3) for x in s])
            for i, fr in enumerate(frames):
                self.frames.append((fr, None, f"at {PLACES[arrived]}: score {s[i]:+.2f}  -> "
                                              f"{'FOOD' if food else 'no food'} ({frac:.0%} frames)"))
        self.place = arrived
        return arrived

    def save_video(self, path):
        out = []
        for ego, chase, note in self.frames:
            right = chase if chase is not None else ego
            im = Image.fromarray(np.concatenate([ego, right], 1))
            ImageDraw.Draw(im).rectangle([0, 0, 447, 14], fill=(0, 0, 0))
            ImageDraw.Draw(im).text((4, 2), note, fill=(255, 255, 255))
            out.append(np.asarray(im))
        if out:
            imageio.mimsave(path, out, fps=20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/mouse_l1/l1_a_top64.pt")
    ap.add_argument("--test-walks", type=int, default=20)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--cond", default="known")
    ap.add_argument("--min-frac", type=float, default=0.3)
    ap.add_argument("--game-seed", type=int, default=0)
    ap.add_argument("--out", default="results/mouse/tmaze_food")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    sense = FoodSense(a.ckpt)
    w = MouseTWalker(sense, min_frac=a.min_frac)
    res = dict(args=vars(a), test=[], trials=[])

    # ---- phase 1: the sensor on its own
    rng = np.random.default_rng(123)
    for i in range(a.test_walks):
        ctx, arm = int(rng.integers(2)), 2 + int(rng.integers(2))
        w.new_trial(ctx)
        arrived = w.walk(0, arm)
        r = dict(ctx=ctx, arm=PLACES[arm], arrived=PLACES[arrived], baited=(arm == 2) == (ctx == 0), **w.last)
        res["test"].append(r)
        print(f"test {i + 1}: arm {r['arm']} baited {r['baited']} ate {r.get('truth_ate')} -> sensed "
              f"{r.get('food')} (frac {r.get('frac', 0):.2f}, max {r.get('score_max', 0):+.2f})", flush=True)
        if i < 4:
            w.save_video(out / f"test{i + 1}_{r['arm']}_{'food' if r['baited'] else 'empty'}.mp4")
    ok = [r["food"] == r["truth_ate"] for r in res["test"] if "food" in r]
    res["sensor_accuracy"] = float(np.mean(ok)) if ok else None
    print(f"SENSOR accuracy {res['sensor_accuracy']} over {len(ok)} arm visits", flush=True)

    # ---- phase 2: System 2 plays, food outcome from the latent
    def outcome(place, ctx, rng_, p_reward=0.98):
        cue = 1 + ctx if place == tmaze.C else 0
        rew = (1 if w.last.get("food") else 2) if place in tmaze.ARMS else 0
        return (cue, rew)
    tmaze.world_outcome = outcome
    world_rng = np.random.default_rng(1000 + a.game_seed)
    agent = tmaze.build(rng=np.random.default_rng(5000 + a.game_seed), **TMAZE[a.cond])
    for t in range(a.trials):
        ctx = tmaze_ctx(a.cond, world_rng)
        w.new_trial(ctx)
        r = tmaze.play_trial(agent, w, ctx, world_rng)
        r.update(trial=t + 1, sensed=w.last)
        res["trials"].append(r)
        path = " -> ".join(PLACES[s["arrived"]] for s in r["steps"])
        print(f"trial {t + 1}: food in {'A' if ctx == 0 else 'B'}; H -> {path}; sensed food "
              f"{w.last.get('food')} (ate {w.last.get('truth_ate')}); q_ctx {r['q_ctx']}", flush=True)
        w.save_video(out / f"trial{t + 1}.mp4")
        (out / "results.json").write_text(json.dumps(res, indent=1))
    tr = res["trials"]
    res["summary"] = dict(food=float(np.mean([x["sensed"].get("truth_ate", False) for x in tr])),
                          cue_first=float(np.mean([x["cue_first"] for x in tr])),
                          sensor_agrees=float(np.mean([x["sensed"].get("food") == x["sensed"].get("truth_ate")
                                                       for x in tr if x["sensed"]])))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print("SUMMARY", res["summary"], "sensor test", res["sensor_accuracy"])


if __name__ == "__main__":
    main()
