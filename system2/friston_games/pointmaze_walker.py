"""Keeper on top-down PointMaze (12 Dec): the three-ball game played by the many-maze JEPA (checkpoints/ts_many/long_f05.pt,
DINOv2 ViT-S/14 frozen + our projector and predictor, trained on 2,000 mazes), with colour screens and the System 2
place graph, the same game code as the ant (three_ball.py, keeper.py).

Maze: PointMaze-medium 'original' (in the many-maze training set). Places (cells, rows = x): H (3,3) the junction,
C (6,3), A (1,1), B (1,6); H is 4-5 moves from each, the three balls are reached through H (checkpoints, as on the ant).
System 1 (s1='l2l1', default): level 2 = the slow level slow_K4_w0.5 (gradient descent over 3 big steps towards the goal
in its latent, every model step), level 1 = the many-maze JEPA steering by MPC-GD (horizon 5, 30 Adam steps, scored on
all imagined steps) to level 2's subgoal. s1='l1': level 1 aims straight at the goal (the 4 Dec 94 % configuration).
A model step = 5 env steps; a leg ends when the ball is within `tol` (max norm) of the place's centre, or after `cap`
model steps. Takeover (as keeper.py): level 2 is skipped and level 1 aims at the next place's real exemplar latent.
Screens: the whole 224 x 224 view turns the ball's colour on arrival; green after a correct touch; System 2 reads them
as the nearest recorded screen latent (DINOv2 + projector).
"""
from __future__ import annotations

import time

import pathlib
import numpy as np
import torch

from .keeper import BALL_RGB, BALL_SYMBOLS, KeeperWalker
from .three_ball import PLACE_TO_WHERE

PLACES = ('H', 'C', 'A', 'B')
PLACE_CELL = {0: (3, 3), 1: (6, 3), 2: (1, 1), 3: (1, 6)}


SCREEN_RGB = {**BALL_RGB, 'white': (255, 255, 255)}            # white = 'correct' feedback (user, 12 Dec 15:49)


class PMScreen:
    def __init__(self, walker, symbols=BALL_SYMBOLS, mode='flat'):
        self.w, self.symbols, self.mode = walker, tuple(symbols), mode
        self.ex, self.A = None, None

    def frame(self, symbol, normal_px, xy=None):
        """flat: the whole view turns the colour. scene (fateh, Dec 15): a ball of that colour appears in the maze at the place
        the agent is at (nearest place), about one cell wide, the agent drawn on top; white = the correct-touch ball."""
        if symbol == 'none':
            return np.asarray(normal_px, np.uint8)
        if self.mode == 'flat':
            return np.broadcast_to(np.array(SCREEN_RGB[symbol], np.uint8), (224, 224, 3)).copy()
        from .scene_objects import fit_pixel_map, draw_outcome
        S = self.w.S
        if self.A is None:
            self.A = fit_pixel_map(S.image, np.argwhere(~np.asarray(self.w.walls)) + self.w.MID)
        xy = self.w.cur_xy() if xy is None else np.asarray(xy, float)
        k = min(self.w.xy, key=lambda j: float(np.abs(xy - self.w.xy[j]).max()))
        on, off = S.image(xy, True), S.image(xy, False)
        ball = np.abs(on.astype(int) - off.astype(int)).sum(-1) > 30
        im = draw_outcome(off, symbol, SCREEN_RGB[symbol], np.r_[self.w.xy[k], 1] @ self.A, float(np.linalg.norm(self.A[0])), self.mode)
        im[ball] = on[ball]
        return im

    def record(self, infos, extra_none=()):
        """extra_none: more plain-maze views (ball anywhere on the floor): with 'none' recorded only at the places, a plain
        view far from them was read as a colour (9 of 224 reads in the first game)"""
        f = self.w.read_feat
        self.ex = {s: np.stack([f(self.frame(s, i['pixels'], i.get('xy')), i) for i in infos]) for s in self.symbols}
        if len(extra_none):
            self.ex['none'] = np.concatenate([self.ex['none'], np.stack([f(i['pixels'], i) for i in extra_none])])

    def read(self, px, info):
        z = self.w.read_feat(px, info)
        d = {s: float(np.min(np.linalg.norm(e - z[None], axis=-1))) for s, e in self.ex.items()}
        return min(d, key=d.get), d


class PointMazeWalker:
    name = 'pointmaze'
    # place-graph and takeover code is shared with the ant (keeper.py)
    refit, _visits_of, _credit, _goal_z, p_rho = (KeeperWalker.refit, KeeperWalker._visits_of, KeeperWalker._credit,
                                                 KeeperWalker._goal_z, KeeperWalker.p_rho)
    ex_lat_flat = KeeperWalker.ex_lat_flat
    save_state, load_state = KeeperWalker.save_state, KeeperWalker.load_state

    def __init__(self, seed=42, cap=60, tol=0.5, n_exemplars=5, log=None, checkpoints=True, s1='l2l1', slow='slow_K4_w0.5',
                 wm='long_f05', opt_steps=30, screens=True, takeover=True, K0=64, refit_every=5, rho_min=0.7, p_min=0.9,
                 n_min=3, q_min=0.9, fb_window=30, frame_every=1, fb_symbol='green', n_none=0, edge_actions=False, latent_arrival=False, n_kernel=30, kernel_q=0.95, place_shift=None, colour_confirm=False, level=None, read='latent', screen_mode='flat'):
        from experiments.pointmaze_ts.eval_s2 import SlowPlanner
        from experiments.pointmaze_ts.many_mazes import Sim, grid_of   # needs gym
        from experiments.pointmaze_ts.mazes import ORIGINAL
        from experiments.pointmaze_ts.play_world import MID, Jepa
        self.torch = torch
        self.J = Jepa(wm)
        self.read = read                  # how screens are read: 'latent' (what System 2 walks in) or raw frozen DINOv2
        self.level = level
        if level:                         # a trained level (train_levels.py) over this world model's latent: every latent
            from experiments.pointmaze_ts.train_levels import Level         # System 2 and level 1 use is head(latent)
            st = torch.load(pathlib.Path(__file__).resolve().parents[2] / 'checkpoints' / 'ts_levels' / f'{level}.pt', map_location='cpu', weights_only=False)
            head = Level(10, D=st['args']['D'], hist=2).head
            head.load_state_dict({k[5:]: v.float() for k, v in st['model'].items() if k.startswith('head.')})
            head.to(self.J.dv).eval().requires_grad_(False)
            raw = self.J.vis
            self.J.vis = lambda z: head(raw(z))
        import os
        torch.set_num_threads(int(os.environ.get('KEEPER_THREADS', torch.get_num_threads())))   # safe_runtime leaves 2 of 4 free
        self.slow = SlowPlanner(slow, self.J.W) if s1 == 'l2l1' else None
        self.S = Sim(); self.walls = grid_of(ORIGINAL); self.S.set_maze(self.walls)
        self.MID, self.cap, self.tol, self.checkpoints, self.s1, self.opt_steps = MID, cap, tol, checkpoints, s1, opt_steps
        self.xy = {k: np.array(c, float) + MID for k, c in PLACE_CELL.items()}
        for k, d in (place_shift or {}).items():                    # move a place inside its cell (maze units)
            self.xy[k] = self.xy[k] + np.asarray(d, float)
        self.rng = np.random.default_rng(seed)
        self.ex = {k: [self._info(self.xy[k] + self.rng.uniform(-0.15, 0.15, 2)) for _ in range(n_exemplars)] for k in PLACE_CELL}
        self.log, self.walks, self.steps_total, self.place = (log if log is not None else []), [], 0, None
        self.screens, self.takeover = screens, takeover
        self.K0, self.refit_every, self.fb_window, self.frame_every = K0, refit_every, fb_window, frame_every
        self.rho_min, self.p_min, self.n_min, self.q_min = rho_min, p_min, n_min, q_min
        self.T = dict(z=[], px=[], qpos=[], qvel=[], xy=[], ep=[])
        self.legs, self.graph, self.trial = [], None, 0
        self.ex_lat = {k: [self.latent(i['pixels'], i) for i in v] for k, v in self.ex.items()}
        self.fb_symbol = fb_symbol                                    # screen colour that means a correct touch
        self.screen = PMScreen(self, BALL_SYMBOLS + ((fb_symbol,) if fb_symbol not in BALL_SYMBOLS else ()), mode=screen_mode)
        from experiments.pointmaze_ts.many_mazes import sample_start
        r2 = np.random.default_rng(seed + 1)
        floor = [self._info(sample_start(self.walls, r2)[:2], r2.uniform(-1, 1, 2)) for _ in range(n_none)]
        ex_infos = [i for v in self.ex.values() for i in v]
        if screen_mode in ('scene', 'shapes'):      # a ball in the scene moves with the agent's spot in the view: remember 25 views per
            r3 = np.random.default_rng(seed + 11)       # place spread over the arrival box (5 at +-0.15 misread white as green)
            ex_infos = [self._info(self.xy[k] + r3.uniform(-tol, tol, 2)) for k in PLACE_CELL for _ in range(25)]
        self.screen.record(ex_infos, floor)
        self.screen_reads = []
        # 4-place edge actions (fateh, Dec 12): System 2's graph is only H, A, C, B. Place latent z_i = mean of the
        # recorded latents at place i; at place i the actions are the edge vectors u_ij = z_j - z_i to the other three
        # places (12 in all) and level 1 steers to z_i + u_ij. B(j | i, u_ij) is counted per edge (reliability), logged only.
        self.edge_actions = edge_actions
        self.z_place = {k: np.mean(v, 0).astype(np.float32) for k, v in self.ex_lat.items()}
        self.U = {(i, j): self.z_place[j] - self.z_place[i] for i in PLACE_CELL for j in PLACE_CELL if i != j}
        self.edge_stats = {f'{PLACES[i]}{PLACES[j]}': [0, 0] for (i, j) in self.U}   # [reached, failed]
        # latent arrival (fateh, Dec 12): the agent decides it has arrived when its current latent is inside a kernel
        # around z_place[j]; the simulator's position is never used to end a leg. Radius r_j = kernel_q quantile of the
        # distance to z_place[j] over n_kernel recorded latents anywhere in the place's arrival box (|dx|,|dy| < tol) at
        # random speeds. The world still decides by true position which screen to show.
        self.latent_arrival, self.true_place, self.kernel = latent_arrival, 'same', None
        self.colour_confirm, self.cols_now, self._arrival_read = colour_confirm, None, None
        if latent_arrival:
            rk = np.random.default_rng(seed + 2)
            def lat_at(xy, v):
                i = self._info(xy, v); return self.latent(i['pixels'], i)
            inside, outside = {}, {}
            for k in PLACE_CELL:
                inside[k] = np.array([np.linalg.norm(lat_at(self.xy[k] + rk.uniform(-tol, tol, 2), rk.uniform(-1, 1, 2))
                                                     - self.z_place[k]) for _ in range(n_kernel)])
                ring = []
                while len(ring) < n_kernel:          # just outside the box (tol..2 tol away), on the floor
                    xy = self.xy[k] + rk.uniform(-2 * tol, 2 * tol, 2)
                    if np.abs(xy - self.xy[k]).max() < tol or self.walls[int(np.floor(xy[0] - MID + 0.5)), int(np.floor(xy[1] - MID + 0.5))]:
                        continue
                    ring.append(np.linalg.norm(lat_at(xy, rk.uniform(-1, 1, 2)) - self.z_place[k]))
                outside[k] = np.array(ring)
            self.r_place = {k: float(np.quantile(inside[k], kernel_q)) for k in PLACE_CELL}
            self.kernel = {PLACES[k]: dict(radius=round(self.r_place[k], 2), inside_median=round(float(np.median(inside[k])), 2),
                                           outside_ring_min=round(float(outside[k].min()), 2),
                                           outside_ring_inside_kernel=int((outside[k] < self.r_place[k]).sum()), n=n_kernel,
                                           other_places={PLACES[j]: round(float(np.linalg.norm(self.z_place[j] - self.z_place[k])), 1)
                                                         for j in PLACE_CELL if j != k}) for k in PLACE_CELL}

    # ------------------------------------------------------------------ world
    def _info(self, xy, v=(0.0, 0.0)):
        x = np.r_[xy, v].astype(float)
        return dict(pixels=self.S.image(x[:2]), qpos=x[:2].copy(), qvel=x[2:].copy(), xy=x[:2].copy())

    def _state(self):
        return dict(qpos=self.x[:2].copy(), qvel=self.x[2:].copy())

    def picture(self):
        return self.S.image(self.x[:2])

    def cur_xy(self):
        return self.x[:2].copy()

    def nearest_place(self, xy=None):
        xy = self.cur_xy() if xy is None else xy
        d = {k: float(np.abs(xy - p).max()) for k, p in self.xy.items()}
        k = min(d, key=d.get)
        return k, d[k]

    def place_at(self, k):
        self.x = np.r_[self.xy[k], 0.0, 0.0]
        self.place = k

    # ------------------------------------------------------------------ latents
    def _tokens(self, px, info):
        return self.J.see(np.asarray(px)[None], np.r_[info['qpos'], info['qvel']][None])

    @torch.no_grad()
    def read_feat(self, px, info):
        """feature a screen is read in. 'latent': the walking latent. 'dino_cls': the frozen DINOv2 CLS token (no projector,
        no head, nothing trained). 'dino_grid': CLS + the patch tokens pooled to a 4x4 grid (fateh, Dec 14: read WHAT from
        raw DINOv2, keep the SVReg level for WHERE)"""
        if self.read == 'latent':
            return self.latent(px, info)
        wm = self.J.wm
        v = (torch.as_tensor(np.ascontiguousarray(np.asarray(px, np.uint8)[None]), device=self.J.dv).permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5
        o = wm.encoder.base_model.forward_features(wm.encoder_transform(v))
        cls = o['x_norm_clstoken'][0]
        if self.read == 'dino_cls':
            return cls.cpu().numpy().astype(np.float32)
        p = o['x_norm_patchtokens'][0]; n = int(round(p.shape[0] ** 0.5))
        g = torch.nn.functional.adaptive_avg_pool2d(p.T.reshape(1, -1, n, n), 4).reshape(-1) / 4   # 16 cells, scaled to CLS size
        return torch.cat([cls, g]).cpu().numpy().astype(np.float32)

    def latent(self, px, info):
        return self.J.vis(self._tokens(px, info)).cpu().numpy()[0].astype(np.float32)

    def _tick(self, ep, px=None):
        px = self.picture() if px is None else px
        st = self._state()
        z = self.latent(px, st)
        for k, v in (('z', z), ('px', np.asarray(px)[::4, ::4]), ('qpos', st['qpos']), ('qvel', st['qvel']), ('xy', self.cur_xy()), ('ep', ep)):
            self.T[k].append(v)
        return len(self.T['z']) - 1, z

    # ------------------------------------------------------------------ screens
    def _show(self, symbol):
        px = self.screen.frame(symbol, self.picture())
        got, _ = self.screen.read(px, self._state())
        self.screen_reads.append((symbol, got))
        return got

    def sense_arrival(self, place, vis_true):
        if getattr(self, '_arrival_read', None) is not None:       # the colour that ended the leg is the arrival read
            got, self._arrival_read = self._arrival_read, None
            return BALL_SYMBOLS.index(got)
        return BALL_SYMBOLS.index(self._show(BALL_SYMBOLS[vis_true]))

    def sense_feedback(self, f_true):
        """green within fb_window env steps (read every model step = 5 env steps, no push) = correct"""
        for _ in range(max(1, self.fb_window // 5)):
            self.x = self.S.rollout(self.x, np.zeros((5, 2)))[-1]
            if self._show(self.fb_symbol if f_true == 1 else 'none') == self.fb_symbol:
                return 1
        return 2

    def check_screens(self, n=100, seed=7):
        rng = np.random.default_rng(seed)
        syms = self.screen.symbols
        conf = {s: {t: 0 for t in syms} for s in syms}
        poses = [self._info(self.xy[k] + rng.uniform(-0.3, 0.3, 2), rng.uniform(-1, 1, 2)) for k in range(4) for _ in range(5)]
        ok = 0
        for i in range(n):
            s = syms[i % len(syms)]
            info = poses[int(rng.integers(len(poses)))]
            got, _ = self.screen.read(self.screen.frame(s, info['pixels'], info.get('xy')), info)
            conf[s][got] += 1; ok += got == s
        return dict(acc=ok / n, n=n, confusion=conf)

    # ------------------------------------------------------------------ planning
    def _act(self, tok, z, target, memo, use_slow):
        """one model step: raw actions (5, 2) and the warm start"""
        J = self.J
        if use_slow:
            self.slow.plan(z[None], target[None], self.x[None])
            sub, m, K = self.slow.sub, self.slow.m, self.slow.K
            zero = J.norm(torch.zeros(5, 2, device=J.dv)); u = zero.expand(1, 5, -1).clone()
            if memo is not None:
                u[:, :memo.shape[1]] = memo
            u.requires_grad_(True); o = torch.optim.Adam([u], 0.1)
            for _ in range(self.opt_steps):
                v, _h = J.roll(tok, u); loss = (m.encode(v[:, K - 1]) - sub).pow(2).mean(); o.zero_grad(); loss.backward(); o.step()
            u = u.detach()
            return (u[:, 0].unflatten(-1, (5, 2)) * J.as_ + J.am).cpu().numpy()[0], u[:, 1:]
        a, mm = J.steer(tok, torch.as_tensor(target[None], device=J.dv), memo, steps=self.opt_steps, mode='all')
        return a[0], mm

    def _run(self, target, dst, path, ticks, ep, budget, use_slow, on_tick=None):
        """steer towards a latent target for up to budget model steps. Returns (reached, steps, stop) where stop is
        what on_tick returned when it ended the run (a new target, or a failure)."""
        memo, steps = None, 0
        while steps < budget:
            px = self.picture()
            tok = self._tokens(px, self._state())
            z = self.J.vis(tok).cpu().numpy()[0]
            ticks.append(self._tick(ep, px)[0])
            if self.latent_arrival:
                d = float(np.linalg.norm(z - self.z_place[dst]))
                in_box = bool(np.abs(self.cur_xy() - self.xy[dst]).max() < self.tol)
                self._arr.append((d, in_box))                    # log only: the world's view of the same moment
                if d < self.r_place[dst]:
                    if not (self.colour_confirm and dst != 0):
                        return True, steps, None                 # the agent concludes it has arrived, from its latent
                    # ball place (fateh, Dec 13): inside the kernel it looks; the world shows the place's screen only if the
                    # ball really is there. Arrival = it reads a colour; a plain view means not there yet, keep steering.
                    k, dk = self.nearest_place()
                    sym = BALL_SYMBOLS[self.cols_now[PLACE_TO_WHERE[k] - 1] + 1] if (dk < self.tol and k != 0) else 'none'
                    got = self._show(sym)
                    if got != 'none':
                        self._arrival_read = got
                        return True, steps, None
                    self._looks_plain += 1
            with torch.enable_grad():
                a, memo = self._act(tok, z, target, memo, use_slow)
            self.x = self.S.rollout(self.x, a)[-1]
            steps += 1
            path.append(self.cur_xy().tolist())
            if not self.latent_arrival and np.abs(self.cur_xy() - self.xy[dst]).max() < self.tol:
                return True, steps, None
            if on_tick is not None:
                r = on_tick(self.T['z'][ticks[-1]])
                if r is not None:
                    if r[0] == 'target':
                        target, memo = r[1], None
                    else:
                        return False, steps, r
        return False, steps, None

    def takeover_route(self, dst, ex_k):
        g = self.graph
        if g is None:
            return None, 'no_graph'
        q = g.posterior(self.latent(self.picture(), self._state()))
        if q.max() < self.q_min:
            return None, f'q={q.max():.2f}'
        s = int(q.argmax())
        goals = g.goal_places(self.ex_lat[dst][ex_k])
        if s in goals:
            return None, 'at_goal_place'
        r = g._route(s, goals)
        if r is None:
            return None, 'no_path'
        for i, j in zip(r[:-1], r[1:]):
            n = g.succ[i, j] + g.fail[i, j]
            if n < self.n_min or self.p_rho(i, j) < self.p_min:
                return None, f'edge {i}->{j} n={int(n)} P={self.p_rho(i, j):.2f}'
        return r, 'ok'

    def _ex_code(self, dst, ex_k):
        return -(sum(len(self.ex[k]) for k in sorted(self.ex) if k < dst) + ex_k + 1)

    def _leg(self, dst, path, src=None):
        ex_k = int(self.rng.integers(len(self.ex[dst])))
        tgt_place = self.ex_lat[dst][ex_k]
        edge = None
        if self.edge_actions and src is not None and src != dst:
            u = self.U[(src, dst)]                      # the edge action
            tgt_place = self.z_place[src] + u           # steering target z_i + u_ij (= z_j)
            edge = dict(edge=f'{PLACES[src]}{PLACES[dst]}', u_norm=round(float(np.linalg.norm(u)), 3))
        ep = len(self.legs)
        ticks = []
        self._arr, self._looks_plain, self._arrival_read = [], 0, None
        route, why = self.takeover_route(dst, ex_k) if self.takeover else (None, 'off')
        leg = dict(trial=self.trial, to=PLACES[dst], planner='l3' if self.s1 == 'l2l1' else 'l1', why=why, route=route,
                   fail_hop=None)
        if edge is not None:
            leg.update(edge)
        steps, reached = 0, False
        if route is not None:
            g = self.graph
            st = dict(k=0, cur=route[0], dwell=0, off=0)

            def hop_target(k):
                return tgt_place if k + 1 >= len(route) - 1 else self.T['z'][int(g.ex_idx[route[k + 1]])]

            def on_tick(z):
                q = g.posterior(z); s = int(q.argmax())
                st['dwell'] = st['dwell'] + 1 if s == st['cur'] else 1; st['cur'] = s
                out = None
                ahead = route[st['k'] + 1:]
                if s in ahead:
                    old = hop_target(st['k'])
                    st['k'] = min(st['k'] + ahead.index(s) + 1, len(route) - 1)
                    new = hop_target(st['k'])
                    if new is not old:
                        out = ('target', new)
                st['off'] = st['off'] + 1 if q[route].sum() < 0.5 else 0
                src = route[st['k']]
                if st['off'] >= 2 or (s == src and st['dwell'] > g.tau_d[s] + 2 * g.sig_d[s] + 1):
                    k = st['k']
                    tgt = int(g.ex_idx[route[k + 1]]) if k + 1 < len(route) - 1 else self._ex_code(dst, ex_k)
                    return ('fail', (len(self.T['z']) - 1, tgt))
                return out
            leg['planner'] = 'dijkstra'
            reached, n, stop = self._run(hop_target(0), dst, path, ticks, ep, self.cap, use_slow=False, on_tick=on_tick)
            steps += n
            leg['graph_steps'], leg['graph_reached'] = n, reached
            if not reached:
                leg['fail_hop'] = stop[1] if stop is not None else (ticks[-1], self._ex_code(dst, ex_k))
                leg['planner'] = 'dijkstra+' + ('l3' if self.s1 == 'l2l1' else 'l1')
        if not reached and self.cap - steps > 0:
            ok, n, _ = self._run(tgt_place, dst, path, ticks, ep, self.cap - steps, use_slow=self.slow is not None)
            steps += n; reached = ok
        leg.update(steps=steps, reached=reached, ticks=ticks)
        if self.latent_arrival:
            box = [b for _, b in self._arr]
            t_true = next((i for i, b in enumerate(box) if b), None)            # first tick the world says "there"
            in_now = bool(np.abs(self.cur_xy() - self.xy[dst]).max() < self.tol)
            kind = ('on_time' if reached and t_true == len(box) - 1 else 'late' if reached and in_now else
                    'false' if reached else 'missed_passed' if t_true is not None else 'missed')
            leg.update(arrival=kind, looks_plain=self._looks_plain, agent_tick=len(box) - 1 if reached else None, true_tick=t_true,
                       d_end=round(self._arr[-1][0], 2) if self._arr else None, r=round(self.r_place[dst], 2))
        if edge is not None:
            self.edge_stats[edge['edge']][0 if reached else 1] += 1
            a, b = self.edge_stats[edge['edge']]
            leg['B_edge'] = round((a + 1) / (a + b + 2), 3)          # Beta(1,1) mean reliability, logged not used
        self.legs.append(leg)
        self._credit(leg)
        self._last_legs.append({k: leg[k] for k in ('planner', 'why', 'route', 'graph_steps', 'graph_reached') if k in leg})
        return reached, steps

    def route(self, src, dst):
        if self.checkpoints and src != 0 and dst != 0:
            return [0, dst]
        return [dst]

    def walk(self, src, dst):
        if src == dst:
            return dst
        t0 = time.time()
        self._last_legs = []
        path, legs, reached, steps = [self.cur_xy().tolist()], [], False, 0
        hop_src = src
        for leg_dst in self.route(src, dst):
            # an edge between two ball places runs through H, as in the earlier games: u_ij = u_iH + u_Hj exactly
            ok, n = self._leg(leg_dst, path, src=hop_src)
            hop_src = leg_dst
            steps += n
            legs.append(dict(to=PLACES[leg_dst], reached=ok, steps=n, **self._last_legs[-1],
                             **{k: self.legs[-1][k] for k in ('edge', 'u_norm', 'B_edge') if k in self.legs[-1]}))
            reached = ok
            if not ok:
                break
        self.steps_total += steps
        self.walks.append(dict(path=np.array(path, np.float32)))
        if self.latent_arrival:
            if reached:
                arrived = dst                              # what the agent believes
            else:                                          # cap hit: its best guess is the nearest place in latent terms
                z = self.latent(self.picture(), self._state())
                arrived = min(PLACE_CELL, key=lambda k: np.linalg.norm(z - self.z_place[k]) / self.r_place[k])
            k, dk = self.nearest_place()
            self.true_place = k if dk < self.tol else None   # the world's view, used only to decide the screen and touch
        else:
            arrived = dst if reached else self.nearest_place()[0]
        self.log.append(dict(src=PLACES[src], dst=PLACES[dst], reached=reached, arrived=PLACES[arrived], steps=steps,
                             legs=legs, seconds=round(time.time() - t0, 1), xy=[round(float(v), 2) for v in self.cur_xy()],
                             **({'true_place': None if self.true_place is None else PLACES[self.true_place]} if self.latent_arrival else {})))
        self.place = arrived
        return arrived

    def save_map(self, path):
        d = {}
        for k in PLACE_CELL:
            d[f'{PLACES[k]}_frames'] = np.stack([i['pixels'] for i in self.ex[k]])
            d[f'{PLACES[k]}_xy'] = np.stack([i['xy'] for i in self.ex[k]]).astype(np.float32)
            d[f'{PLACES[k]}_z'] = np.stack(self.ex_lat[k])
            d[f'{PLACES[k]}_zplace'] = self.z_place[k]
        for (i, j), u in self.U.items():
            d[f'u_{PLACES[i]}{PLACES[j]}'] = u
        np.savez_compressed(path, walls=self.walls, **d)

    def save_walks(self, path):
        np.savez_compressed(path, **{f'walk{i:03d}_path': w['path'] for i, w in enumerate(self.walks)})

    def close(self):
        pass


class FourPlaceWalker(PointMazeWalker):
    """System 2's only graph is its 4 places H, A, C, B (fateh, Dec 13). Nothing else is in this architecture: no 64-place
    graph, no Dijkstra, no takeover. Everything System 2 gets comes through the encoder: place latents z_i (recorded
    pictures), edge actions u_ij = z_j - z_i, arrival = its latent inside the kernel around z_j, screens read from latents.
    Level 1 alone steers each edge to z_i + u_ij. The arm places A and B sit arm_shift off their room corner."""

    def __init__(self, arm_shift=0.3, kernel_q=0.95, colour_confirm=False, **kw):
        kw.update(takeover=False, edge_actions=True, latent_arrival=True, s1='l1', kernel_q=kernel_q, colour_confirm=colour_confirm,
                  place_shift={2: (arm_shift, arm_shift), 3: (arm_shift, -arm_shift)})   # A room +x+y, B room +x-y
        super().__init__(**kw)
        self.arm_shift = arm_shift

    def refit(self, *a, **k):
        raise RuntimeError('the 4-place architecture has no place graph')

    def takeover_route(self, dst, ex_k):
        raise RuntimeError('the 4-place architecture has no Dijkstra')

    def _credit(self, leg):
        pass

    def save_map(self, path):
        super().save_map(path)
        d = dict(np.load(path)); d.update({f'{PLACES[k]}_centre': self.xy[k] for k in PLACE_CELL})
        np.savez_compressed(path, **d)
