"""Step 6 of the Ant T-maze plan: the Friston games with the frozen ant H-JEPA as System 1 (and replays).

  python experiments/friston_games/play_on_ant.py --game tmaze --cond known --trials 4 --out results/friston_games/ant_replay/tmaze
  python experiments/friston_games/play_on_ant.py --game threeball --cond full --trials 2 --out results/friston_games/ant_replay/threeball

Saves: map.npz (what System 2 holds: exemplar frames, xy, z1-z3 per place), trials.json (per step: action, G,
beliefs, outcomes; per trial: counts / rule posterior), walks.npz (frames and xy path of every walk), walks.json.
Every trial starts at H; the walk back to H between trials is logged as a return walk (not a System 2 decision).
One game per process (one World per process on Windows).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.friston_games.run_agents import TMAZE, THREEBALL, tmaze_ctx  # noqa: E402
from system2.friston_games import three_ball, tmaze  # noqa: E402
from system2.friston_games.three_ball import WHERE_TO_PLACE  # noqa: E402
from system2.friston_games.ant_walker import AntWalker  # noqa: E402


class _replay:
    """Feeds a recorded trial back into the agent: the recorded action at each step and the recorded arrival."""

    def __init__(self, agent, steps):
        self.us = [s['u'] for s in steps]
        self.arr = [s['arrived'] for s in steps]
        self.screens = 'vis_true' in steps[0] if steps else False      # replay what System 2 read off the screens
        self.vis = [s['vis'] for s in steps]
        self.fbs = [s['fb'] for s in steps if s['choice']]
        self.tw = [s.get('true_where') for s in steps]             # latent arrival: where the world had the agent
        act = agent.act

        def fixed_act():
            u, G, p = act()
            return self.us.pop(0), G, p
        agent.act = fixed_act
        self.agent, self.orig = agent, act

    def walk(self, src, dst):
        place = self.arr.pop(0)
        tw = self.tw.pop(0)                                         # replay a false/missed arrival as it happened
        self.true_place = 'same' if tw is None else WHERE_TO_PLACE[tw]
        if not self.arr:
            self.agent.act = self.orig
        return place

    def sense_arrival(self, place, vis_true):
        return self.vis.pop(0)

    def sense_feedback(self, f_true):
        return self.fbs.pop(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', choices=['tmaze', 'threeball'], required=True)
    ap.add_argument('--cond', default=None)
    ap.add_argument('--trials', type=int, default=4)
    ap.add_argument('--game-seed', type=int, default=0)
    ap.add_argument('--budget', type=int, default=0, help='env steps per leg; 0 = open (safety cap 700)')
    ap.add_argument('--tol', type=float, default=1.5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-checkpoints', action='store_true', help='aim straight at the place (no route through H)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--resume-from', default=None,
                    help='threeball: trials.json of an earlier run; its trials are replayed into the agent '
                         '(same actions, arrivals, feedback) and play continues with the next trial')
    ap.add_argument('--after-commit', type=int, default=-1,
                    help='threeball: stop this many trials after System 2 commits to a rule (-1 = never stop early)')
    ap.add_argument('--touch', action='store_true', help='threeball: a choice is a touch of the ball where the ant is '
                    '(Keeper G5 default); implied by --screens')
    ap.add_argument('--screens', action='store_true', help='threeball: outcomes from colour screens read in the latent')
    ap.add_argument('--takeover', action='store_true', help='threeball: the place graph takes legs over (skips level 3)')
    ap.add_argument('--head', default=str(ROOT / 'checkpoints' / 'tmaze_colour' / 'fast_l3_D384_lam30.pt'))
    ap.add_argument('--ckpt', default=None, help='H-JEPA checkpoint (default data/ckpts/ant/ant_hjepa_l3/seed<seed>)')
    ap.add_argument('--refit-every', type=int, default=5)
    ap.add_argument('--rho-min', type=float, default=0.7)
    ap.add_argument('--p-min', type=float, default=0.9)
    ap.add_argument('--check-screens', type=int, default=0, help='G1: read this many screens first, then play')
    ap.add_argument('--kernel-q', type=float, default=0.95, help='pointmaze4: kernel radius quantile')
    ap.add_argument('--colour-confirm', action='store_true', help='pointmaze4: at a ball place arrival needs a colour read')
    ap.add_argument('--screen-mode', default='flat', choices=['flat', 'scene', 'shapes'], help='pointmaze4: outcome as a full-view colour (flat), a ball drawn in the maze at the place (scene), or a coloured shape there (shapes)')
    ap.add_argument('--read', default='latent', choices=['latent', 'dino_cls', 'dino_grid'], help='pointmaze4: read screens in the walking latent or in raw frozen DINOv2 features')
    ap.add_argument('--level', default=None, help='pointmaze4: trained level over the lab world model, e.g. fast_K1_D384_lam30')
    ap.add_argument('--arm-shift', type=float, default=0.3, help='pointmaze4: A and B off their room corner')
    ap.add_argument('--world', choices=['ant', 'pointmaze', 'pointmaze4'], default='ant',
                    help='pointmaze: top-down PointMaze-medium, many-maze JEPA (pointmaze_walker.py)')
    ap.add_argument('--cap', type=int, default=60, help='pointmaze: model steps per leg (1 model step = 5 env steps)')
    ap.add_argument('--s1', choices=['l2l1', 'l1'], default='l2l1', help='pointmaze System 1: slow level + JEPA, or JEPA alone')
    ap.add_argument('--fb-colour', default='green', choices=['green', 'white'], help='pointmaze: screen colour of a correct touch')
    ap.add_argument('--latent-arrival', action='store_true', help='pointmaze: a leg ends when the latent enters a kernel around z_j')
    ap.add_argument('--edge-actions', action='store_true', help='pointmaze: 4-place graph, actions u_ij = z_j - z_i')
    ap.add_argument('--n-none', type=int, default=0, help='pointmaze: extra plain-maze screen exemplars at random floor poses')
    ap.add_argument('--K0', type=int, default=64, help='place graph: number of places before merging')
    ap.add_argument('--opt-steps', type=int, default=30, help='pointmaze: Adam steps per model step (MPC by gradient descent)')
    a = ap.parse_args()
    keeper = a.screens or a.takeover
    a.touch = a.touch or a.screens
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    world_rng = np.random.default_rng(1000 + a.game_seed)
    agent_rng = np.random.default_rng(5000 + a.game_seed)
    log = []
    if a.world == 'pointmaze4':        # 4 places, edge actions, latent arrival, level 1; no place graph or Dijkstra
        from system2.friston_games.pointmaze_walker import FourPlaceWalker
        keeper, a.takeover = True, False
        w = FourPlaceWalker(arm_shift=a.arm_shift, kernel_q=a.kernel_q, colour_confirm=a.colour_confirm, seed=a.seed, cap=a.cap, tol=0.5, log=log, checkpoints=not a.no_checkpoints,
                            opt_steps=a.opt_steps, screens=a.screens, fb_symbol=a.fb_colour, n_none=a.n_none, read=a.read, screen_mode=a.screen_mode,
                            **(dict(wm=None, level=a.level) if a.level else {}))
        if a.check_screens:
            g1 = w.check_screens(a.check_screens)
            (out / 'g1_screens.json').write_text(json.dumps(g1, indent=1))
            print(json.dumps({'G1': g1['acc'], 'n': g1['n']}), flush=True)
    elif a.world == 'pointmaze':
        from system2.friston_games.pointmaze_walker import PointMazeWalker
        keeper = True
        w = PointMazeWalker(seed=a.seed, cap=a.cap, tol=a.tol if a.tol != 1.5 else 0.5, log=log,
                            checkpoints=not a.no_checkpoints, s1=a.s1, opt_steps=a.opt_steps, screens=a.screens,
                            takeover=a.takeover, refit_every=a.refit_every, rho_min=a.rho_min, p_min=a.p_min, K0=a.K0, fb_symbol=a.fb_colour, n_none=a.n_none, edge_actions=a.edge_actions, latent_arrival=a.latent_arrival)
        if a.check_screens:
            g1 = w.check_screens(a.check_screens)
            (out / 'g1_screens.json').write_text(json.dumps(g1, indent=1))
            print(json.dumps({'G1': g1['acc'], 'n': g1['n']}), flush=True)
    elif keeper:
        import torch
        from system2.friston_games.keeper import KeeperWalker, load_head
        w = KeeperWalker(seed=a.seed, budget=a.budget, tol=a.tol, log=log, checkpoints=not a.no_checkpoints,
                         ckpt=a.ckpt, head=load_head(a.head, torch), screens=a.screens, takeover=a.takeover,
                         refit_every=a.refit_every, rho_min=a.rho_min, p_min=a.p_min)
        if a.check_screens:
            g1 = w.check_screens(a.check_screens)
            (out / 'g1_screens.json').write_text(json.dumps(g1, indent=1))
            print(json.dumps({'G1': g1['acc'], 'n': g1['n']}), flush=True)
    else:
        w = AntWalker(seed=a.seed, budget=a.budget, tol=a.tol, log=log, checkpoints=not a.no_checkpoints, ckpt=a.ckpt)
    w.save_map(out / 'map.npz')
    if getattr(w, 'kernel', None):
        (out / 'kernel.json').write_text(json.dumps(w.kernel, indent=1)); print(json.dumps({'kernel': w.kernel}), flush=True)
    recs = []
    try:
        w.place_at(0)
        if a.game == 'tmaze':
            agent = tmaze.build(rng=agent_rng, **TMAZE[a.cond or 'known'])
        else:
            agent = three_ball.build(rng=agent_rng, touch=a.touch, **THREEBALL[a.cond or 'full'])
        start = 0
        if a.resume_from:
            assert a.game == 'threeball'
            old = json.loads(pathlib.Path(a.resume_from).read_text())['trials']
            for r in old:
                cols = tuple(int(x) for x in world_rng.integers(3, size=3))   # keep the world's colour sequence
                assert list(cols) == r['cols'], (cols, r['cols'])
                rep = _replay(agent, r['steps'])
                r2 = three_ball.play_trial(agent, rep, cols)
                assert [s['u'] for s in r2['steps']] == [s['u'] for s in r['steps']]
                r['replayed'] = True
                recs.append(r)
                print(json.dumps({'replayed': r['trial'], 'log_odds': r2.get('log_odds'), 'n_plausible': r2.get('n_plausible')}), flush=True)
            start = len(old)
            w.place = 0
            if keeper:
                rdir = pathlib.Path(a.resume_from).parent
                w.load_state(rdir)
                old_walks = rdir / 'walks.json'
                if old_walks.exists():
                    log.extend(json.loads(old_walks.read_text()))
                if a.takeover and start >= a.refit_every:
                    w.refit()
        for t in range(start, a.trials):
            if w.place != 0:
                w.walk(w.place, 0)
                log[-1]['return'] = True
                if w.place != 0:                       # return walk failed (ant stuck): put it back at H
                    w.place_at(0)
                    log[-1]['reset_to_H'] = True
            n0 = len(log)
            if a.game == 'tmaze':
                ctx = tmaze_ctx(a.cond or 'known', world_rng)
                r = tmaze.play_trial(agent, w, ctx, world_rng)
            else:
                cols = tuple(int(x) for x in world_rng.integers(3, size=3))
                if keeper:
                    w.trial = t + 1
                    w.cols_now = cols                          # the world's balls, used only by the world to pick a screen
                r = three_ball.play_trial(agent, w, cols)
            r['trial'] = t + 1
            if keeper:
                legs = [l for l in w.legs if l['trial'] == t + 1]
                r['seconds'] = round(sum(x.get('seconds', 0) for x in log[n0:]), 1)
                if a.world == 'pointmaze4':
                    r['legs'] = dict(n=len(legs), reached=sum(l['reached'] for l in legs),
                                     arrival={k: sum(l.get('arrival') == k for l in legs) for k in ('on_time', 'late', 'false', 'missed', 'missed_passed')})
                else:
                    r['legs'] = dict(n=len(legs), dijkstra=sum('dijkstra' in l['planner'] for l in legs),
                                     reached=sum(l['reached'] for l in legs),
                                     graph_reached=sum(bool(l.get('graph_reached')) for l in legs))
                if a.takeover and (t + 1) % a.refit_every == 0:
                    g = w.refit()
                    r['refit'] = None if g is None else dict(K=int(g.K), ticks=len(w.T['z']))
            r['walks'] = list(range(n0, len(log)))
            recs.append(r)
            print(json.dumps({k: v for k, v in r.items() if k not in ('steps',)}), flush=True)
            (out / 'trials.json').write_text(json.dumps(dict(game=a.game, cond=a.cond, trials=recs), indent=1))
            (out / 'walks.json').write_text(json.dumps(log, indent=1))
            w.save_walks(out / 'walks.npz')
            if keeper:
                w.save_state(out)
                if getattr(w, 'edge_actions', False):
                    (out / 'edges.json').write_text(json.dumps(dict(
                        u_norm={f'{"HCAB"[i]}{"HCAB"[j]}': round(float(np.linalg.norm(u)), 3) for (i, j), u in w.U.items()},
                        reached_failed=w.edge_stats), indent=1))
            if a.game == 'threeball' and a.after_commit >= 0 and agent.committed is not None:
                commit_at = next(x['trial'] for x in recs if x.get('commit') is not None)
                if t + 1 >= commit_at + a.after_commit:
                    break
    finally:
        w.close()


if __name__ == '__main__':
    main()
