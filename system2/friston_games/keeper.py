"""Keeper Part A (Monday plan, 14-15 Dec; first wired 12 Dec on the cloud machine): the three-ball game with
screens, and the System 2 place graph taking legs over from H-JEPA's level 3.

Screens. On arrival at a ball place the whole view turns that ball's colour (red, green, blue). After a touch, the
view turns green if the choice was correct; no green within `fb_window` env steps means incorrect (there is no grey
screen). System 2 gets no symbol: it encodes what it sees (encoder -> z3 -> fast SVReg head) and takes the nearest
screen it recorded beforehand at the place exemplar poses.

Place graph. Every `frame_every` env steps of every leg is a tick: the fast-head latent of the frame, with the frame
and the ant's state (so any tick can be a real goal image). Places = k-means (K0 = 64) on those latents, refit every
`refit_every` trials (system2/place_graph.py, dwell + Dijkstra + rho). Each real leg adds a success or a failure to
the edges it used: a reached leg -> every edge it crossed succeeds; a failed level-3 leg -> its last edge fails
(assumption: level 3 gives no hop, so the last edge is the best guess); a failed graph hop -> that hop fails.

Takeover. At the start of a leg, System 2 localises the ant (max q(s|z) >= q_min) and routes over places to the
goal's places. If every route edge has >= n_min real traversals and P(rho > rho_min) >= p_min (Beta(1+succ, 1+fail)),
the graph leads the leg: the next place's real exemplar frame is level 2's goal and level 3 is skipped (H-JEPA's
solver.skip_levels). On a failure (dwell > tau + 2 sigma + 1 ticks in the hop's source place, or the posterior mass
on the route < 0.5 for two ticks in a row) that hop gets a failure and level 3 plans the rest of the leg.
"""
from __future__ import annotations

import json
import pathlib
import pickle
from copy import deepcopy

import numpy as np

from .ant_walker import PLACES, AntWalker

BALL_SYMBOLS = ('none', 'red', 'green', 'blue')
BALL_RGB = {'red': (220, 30, 30), 'green': (30, 200, 60), 'blue': (30, 60, 230)}


def load_head(path, torch):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    nn = torch.nn
    head = nn.Sequential(nn.Linear(ck['in_dim'], 2048), nn.GELU(), nn.Linear(2048, ck['D']))
    head.load_state_dict({k: v.float() for k, v in ck['head'].items()})
    return head.to('cuda' if torch.cuda.is_available() else 'cpu').eval().requires_grad_(False)


class BallScreen:
    """The three-ball screens, read from the latent as colour_screen.ColourScreen does for the T-maze."""

    def __init__(self, walker):
        self.w = walker
        self.shape = np.asarray(walker.ex[0][0]['pixels']).shape
        self.ex = None

    def frame(self, symbol, normal_px):
        if symbol == 'none':
            return np.asarray(normal_px, np.uint8)
        return np.broadcast_to(np.array(BALL_RGB[symbol], np.uint8), self.shape).copy()

    def record(self, infos):
        self.ex = {s: np.stack([self.w.latent(self.frame(s, i['pixels']), i) for i in infos]) for s in BALL_SYMBOLS}

    def read(self, px, info):
        z = self.w.latent(px, info)
        d = {s: float(np.min(np.linalg.norm(e - z[None], axis=-1))) for s, e in self.ex.items()}
        return min(d, key=d.get), d


class KeeperWalker(AntWalker):
    def __init__(self, *args, head=None, screens=True, takeover=True, K0=64, refit_every=5, rho_min=0.7, p_min=0.9,
                 n_min=3, q_min=0.9, fb_window=30, skip_level=3, **kw):
        super().__init__(*args, **kw)
        self.head, self.screens, self.takeover = head, screens, takeover
        self.K0, self.refit_every, self.fb_window, self.skip_level = K0, refit_every, fb_window, skip_level
        self.rho_min, self.p_min, self.n_min, self.q_min = rho_min, p_min, n_min, q_min
        self.T = dict(z=[], px=[], qpos=[], qvel=[], xy=[], ep=[])   # ticks (place-graph data and goal frames)
        self.legs, self.graph, self.trial = [], None, 0
        self.ex_lat = {k: [self.latent(i['pixels'], i) for i in v] for k, v in self.ex.items()}
        self.screen = BallScreen(self)
        self.screen.record([i for v in self.ex.values() for i in v])
        self.screen_reads = []                                         # (true symbol, read symbol) of every screen

    # ------------------------------------------------------------------ latents
    def latent(self, px, info):
        """System 2's latent of a frame: z3 through the fast SVReg head (z3 itself without a head)."""
        z = self._encode(px, info)['embed_3'].reshape(-1).astype(np.float32)
        if self.head is None:
            return z
        t = self.torch
        p = next(self.head.parameters())
        with t.no_grad():
            return self.head(t.as_tensor(z, device=p.device, dtype=p.dtype)[None]).float().cpu().numpy()[0]

    def _state(self):
        e = self.loco.env
        return dict(qpos=e.data.qpos.copy(), qvel=e.data.qvel.copy())

    def _tick(self, ep):
        px = np.array(self.world.infos['pixels'][0, -1], np.uint8)
        st = self._state()
        z = self.latent(px, st)
        for k, v in (('z', z), ('px', px), ('qpos', st['qpos']), ('qvel', st['qvel']), ('xy', self.cur_xy()), ('ep', ep)):
            self.T[k].append(v)
        return len(self.T['z']) - 1, z

    # ------------------------------------------------------------------ screens
    def _show(self, symbol):
        st = self._state()
        px = self.screen.frame(symbol, self.world.infos['pixels'][0, -1])
        got, _ = self.screen.read(px, st)
        self.screen_reads.append((symbol, got))
        return got

    def sense_arrival(self, place, vis_true):
        """The world shows the ball's colour on arrival (nothing at H); System 2 reads it. Returns visual outcome."""
        got = self._show(BALL_SYMBOLS[vis_true])
        return BALL_SYMBOLS.index(got)

    def sense_feedback(self, f_true):
        """After a touch: green within fb_window env steps = correct (1), otherwise incorrect (2)."""
        zero = np.zeros(self.world.envs.action_space.shape, dtype=np.float32)
        for _ in range(self.fb_window):
            self.world.envs.unwrapped._autoreset_envs = np.zeros((1,))
            self.world.states, _, _, _, self.world.infos = self.world.envs.step(zero)
            if self._show('green' if f_true == 1 else 'none') == 'green':
                return 1
        return 2

    def check_screens(self, n=100, seed=7):
        """G1: n screens at fresh settled poses of the four places (not the recorded ones). Returns accuracy."""
        rng = np.random.default_rng(seed)
        ok = 0
        conf = {s: {t: 0 for t in BALL_SYMBOLS} for s in BALL_SYMBOLS}
        poses = [self.loco.settled_info_from_xy(self.xy[k], render_pixels=True) for k in range(4) for _ in range(5)]
        for i in range(n):
            s = BALL_SYMBOLS[i % 4]
            info = poses[int(rng.integers(len(poses)))]
            got, _ = self.screen.read(self.screen.frame(s, info['pixels']), info)
            conf[s][got] += 1
            ok += got == s
        return dict(acc=ok / n, n=n, confusion=conf)

    # ------------------------------------------------------------------ place graph
    def refit(self):
        from system2.place_graph import PlaceGraph
        Z = np.stack(self.T['z']); EP = np.asarray(self.T['ep'])
        if len(Z) < 4 * self.K0:
            return None
        g = PlaceGraph(dwell=True, planner='dijkstra', rho=True, K0=self.K0, seed=0).fit(Z, EP)
        g.lab_all = np.array([int(g.posterior(z).argmax()) for z in Z])
        self.graph = g
        for leg in self.legs:                                          # credit every real leg again, new places
            self._credit(leg)
        return g

    def _visits_of(self, ticks):
        out = []
        for p in self.graph.lab_all[ticks] if len(ticks) else []:
            if not out or out[-1] != p:
                out.append(int(p))
        return out

    def _credit(self, leg):
        g = self.graph
        if g is None:
            return
        if len(g.lab_all) < len(self.T['z']):                          # label ticks recorded since the fit
            new = [int(g.posterior(z).argmax()) for z in self.T['z'][len(g.lab_all):]]
            g.lab_all = np.concatenate([g.lab_all, np.array(new, int)])
        v = self._visits_of(np.asarray(leg['ticks'], int))
        edges = list(zip(v[:-1], v[1:]))
        fail = None
        if leg.get('fail_hop') is not None:                            # graph hop that failed: (src tick, target tick)
            a, b = leg['fail_hop']
            fail = (int(g.lab_all[a]), int(g.posterior(self._goal_z(b)).argmax()))
        elif not leg['reached'] and edges:
            fail = edges[-1]
        for e in edges:
            if e != fail and e[0] != e[1]:
                g.succ[e] += 1
        if fail is not None and fail[0] != fail[1]:
            g.fail[fail] += 1

    def _goal_z(self, b):
        return self.T['z'][b] if b >= 0 else self.ex_lat_flat[-b - 1]

    @property
    def ex_lat_flat(self):
        return [z for k in sorted(self.ex_lat) for z in self.ex_lat[k]]

    def p_rho(self, i, j):
        from scipy.stats import beta
        return float(beta.sf(self.rho_min, 1 + self.graph.succ[i, j], 1 + self.graph.fail[i, j]))

    def takeover_route(self, dst, ex_k):
        """Route over places from where the ant is to place dst, or (None, reason)."""
        g = self.graph
        if g is None:
            return None, 'no_graph'
        q = g.posterior(self.latent(self.world.infos['pixels'][0, -1], self._state()))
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

    # ------------------------------------------------------------------ legs
    def _goal_step(self, px, qpos, qvel, xy):
        prop = np.concatenate([qpos[2:], qvel]).astype(np.float32)
        return {'goal': np.asarray(px)[None, None], 'goal_proprio': prop[None, None],
                'goal_xy': np.asarray(xy, np.float32)[None, None]}

    def _env_step(self, goal_step, dst, frames, path, steps):
        self.world.infos.update(deepcopy(goal_step))
        self.world.envs.unwrapped._autoreset_envs = np.zeros((1,))
        self.world.step()
        self.world.envs.unwrapped._autoreset_envs = np.zeros((1,))
        if steps % self.frame_every == 0:
            frames.append(np.array(self.world.infos['pixels'][0, -1]))
            path.append(self.cur_xy().tolist())
        return bool(self.world.terminateds[0]) or np.linalg.norm(self.cur_xy() - self.xy[dst]) < self.tol

    def _graph_leg(self, route, dst, ex, frames, path, ticks, ep, budget):
        """Level 3 skipped: level 2 aims at the real exemplar frame of the next place on the route; the last goal is
        the place's own exemplar. Returns (reached, steps, fail_hop or None)."""
        g = self.graph
        k, cur, dwell, off = 0, route[0], 0, 0
        steps = 0

        def hop_goal(k):
            if k + 1 >= len(route) - 1:                                 # last hop: the place itself
                return self._goal_step(ex['pixels'], ex['qpos'], ex['qvel'], ex['xy']), -1
            b = int(g.ex_idx[route[k + 1]])
            return self._goal_step(self.T['px'][b], self.T['qpos'][b], self.T['qvel'][b], self.T['xy'][b]), b

        gs, gb = hop_goal(0)
        self.policy.reset(); self.policy.eval_budget = budget
        self.solver.skip_levels = (self.skip_level,)
        try:
            while steps < budget:
                steps += 1
                if self._env_step(gs, dst, frames, path, steps):
                    return True, steps, None
                if steps % self.frame_every:
                    continue
                ti, z = self._tick(ep); ticks.append(ti)
                q = g.posterior(z); s = int(q.argmax())
                dwell = dwell + 1 if s == cur else 1
                cur = s
                ahead = route[k + 1:]
                if s in ahead:                                          # moved on along the route
                    k += ahead.index(s) + 1
                    k = min(k, len(route) - 1)
                    gs2, gb2 = hop_goal(k) if k < len(route) - 1 else (gs, gb)
                    if gb2 != gb:
                        gs, gb = gs2, gb2
                        self.policy.reset(); self.policy.eval_budget = budget - steps
                off = off + 1 if q[route].sum() < 0.5 else 0
                src = route[k]
                overdue = s == src and dwell > g.tau_d[s] + 2 * g.sig_d[s] + 1
                if off >= 2 or overdue:
                    tgt = int(g.ex_idx[route[k + 1]]) if k + 1 < len(route) else -1
                    return False, steps, (ti, tgt if k + 1 < len(route) - 1 else self._ex_code(dst, ex))
            return False, steps, (ticks[-1] if ticks else 0, self._ex_code(dst, ex))
        finally:
            self.solver.skip_levels = ()

    def _ex_code(self, dst, ex):
        flat = [i for k in sorted(self.ex) for i in self.ex[k]]
        return -(next(n for n, i in enumerate(flat) if i is ex) + 1)

    def _l3_leg(self, dst, ex, frames, path, ticks, ep, budget):
        gs = self._goal_step(ex['pixels'], ex['qpos'], ex['qvel'], ex['xy'])
        self.policy.reset(); self.policy.eval_budget = budget
        steps = 0
        while steps < budget:
            steps += 1
            if self._env_step(gs, dst, frames, path, steps):
                return True, steps
            if steps % self.frame_every == 0:
                ticks.append(self._tick(ep)[0])
        return False, steps

    def _leg(self, dst, frames, path):
        ex_k = int(self.rng.integers(len(self.ex[dst])))
        ex = self.ex[dst][ex_k]
        self._find('set_navigation_goal')(goal_xy=self.xy[dst])
        ep = len(self.legs)
        ticks = [self._tick(ep)[0]]
        route, why = self.takeover_route(dst, ex_k) if self.takeover else (None, 'off')
        leg = dict(trial=self.trial, to=PLACES[dst], planner='l3', why=why, route=route, fail_hop=None)
        steps, reached = 0, False
        with self.torch.enable_grad():
            if route is not None:
                leg['planner'] = 'dijkstra'
                reached, n, fail = self._graph_leg(route, dst, ex, frames, path, ticks, ep, self.budget)
                steps += n
                leg['graph_steps'], leg['graph_reached'] = n, reached
                if not reached:
                    leg['fail_hop'] = fail
                    leg['planner'] = 'dijkstra+l3'
            if not reached and self.budget - steps > 0:
                ok, n = self._l3_leg(dst, ex, frames, path, ticks, ep, self.budget - steps)
                steps += n; reached = ok
        leg.update(steps=steps, reached=reached, ticks=ticks)
        self.legs.append(leg)
        self._credit(leg)
        self._last_legs.append({k: leg[k] for k in ('planner', 'why', 'route', 'graph_steps', 'graph_reached') if k in leg})
        return reached, steps, np.asarray(ex['pixels'], np.uint8)

    def walk(self, src, dst):
        self._last_legs = []
        arrived = super().walk(src, dst)
        if src != dst:
            for d, extra in zip(self.log[-1]['legs'], self._last_legs):
                d.update(extra)
        return arrived

    # ------------------------------------------------------------------ saving / resuming
    def save_state(self, out):
        out = pathlib.Path(out)
        np.savez_compressed(out / 'keeper_ticks.npz', **{k: np.stack(v) if k != 'ep' else np.asarray(v)
                                                         for k, v in self.T.items() if len(v)})
        legs = [{**l, 'route': [int(x) for x in l['route']] if l.get('route') else None,
                 'fail_hop': [int(x) for x in l['fail_hop']] if l.get('fail_hop') else None} for l in self.legs]
        (out / 'legs.json').write_text(json.dumps(legs))
        (out / 'screens.json').write_text(json.dumps(self.screen_reads))
        if self.graph is not None:
            with open(out / 'place_graph.pkl', 'wb') as f:
                pickle.dump(self.graph, f)

    def load_state(self, out):
        out = pathlib.Path(out)
        d = np.load(out / 'keeper_ticks.npz')
        self.T = {k: list(d[k]) for k in ('z', 'px', 'qpos', 'qvel', 'xy')}
        self.T['ep'] = [int(x) for x in d['ep']]
        self.legs = [{**l, 'fail_hop': tuple(l['fail_hop']) if l.get('fail_hop') else None}
                     for l in json.loads((out / 'legs.json').read_text())]
        if (out / 'screens.json').exists():
            self.screen_reads = [tuple(x) for x in json.loads((out / 'screens.json').read_text())]
