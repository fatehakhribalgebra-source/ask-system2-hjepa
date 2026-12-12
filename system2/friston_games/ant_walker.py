"""System 1 for the Friston games: the frozen released 3-level ant H-JEPA walks between the four places.

Places live in antmaze-medium (8 x 8 cells, the drawing's arena): H (3,4) junction, C (3,2), A (2,5), B (5,4).
Each place is held by System 2 as EXEMPLARS: frames of the ant settled there (settled_info_from_xy), with their
latents z1, z2, z3 from H-JEPA's own encoders (not as x, y points). A walk "go to j" = one exemplar of j becomes the
goal image of H-JEPA's planner (L3 -> L2 -> L1), with no world reset between walks: only the goal changes (the eval
loop re-applies infos['goal'] before every step; we swap that dict, reset the policy's action buffer and step
counter, and move the env's navigation goal so its "reached" flag follows the new place).

Arrival (v1, as the drawing's "game master reports o as symbols"): the true xy is within `tol` of the place's centre,
or the env's goal flag fires. After the budget, System 2 is told the nearest place (it decides again).
Place by latent (v2): nearest exemplar in z (recorded alongside, for checking, not used for decisions yet).

One World per process (Windows glfw black-frame trap): build one AntWalker per game process.
"""
from __future__ import annotations

import os
import pathlib
import sys
import time
from copy import deepcopy

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
HJ = ROOT / 'H-JEPA' / 'h_jepa'

PLACES = ('H', 'C', 'A', 'B')
PLACE_IJ = {0: (3, 4), 1: (3, 2), 2: (2, 5), 3: (5, 4)}


class AntWalker:
    name = 'ant'

    OPEN_CAP = 700                                                   # "open" budget: safety cap per leg only

    def __init__(self, seed=42, levels=3, budget=0, tol=1.5, n_exemplars=5, settle_seed=0, log=None, frame_every=5,
                 checkpoints=True, ckpt=None):
        """budget = env steps per leg; 0 = open (walk until the place is reached, safety cap OPEN_CAP)."""
        self.open_budget = budget <= 0
        budget = self.OPEN_CAP if budget <= 0 else budget
        self.frame_every, self.walks = frame_every, []                 # frames + xy path of every walk (replays)
        self.checkpoints = checkpoints                                 # False: aim straight at the place (new models)
        self.name = 'ant' + ('' if checkpoints else '_direct')
        os.environ.setdefault('HJEPA_HOME', str(ROOT / 'data'))
        os.environ['MUJOCO_GL'] = 'glfw' if os.name == 'nt' else 'egl'
        sys.path.insert(0, str(HJ)); sys.path.insert(0, str(ROOT))
        import torch
        from omegaconf import OmegaConf
        import planning_eval as pe
        import stable_worldmodel as swm
        self.torch = torch
        cfg = OmegaConf.load(HJ / 'config' / 'eval' / f'ant_l{levels}.yaml')
        cfg.seed = seed
        name = f'ant_hjepa_l{levels}'
        cfg.policy = str(ckpt or ROOT / 'data' / 'ckpts' / 'ant' / name / f'seed{seed}' / f'{name}_object.ckpt')
        cfg.cache_dir = os.environ['HJEPA_HOME']
        cfg.eval.eval_budget = budget
        if not torch.cuda.is_available():                           # CPU machine (cloud): plan on the CPU
            for lv in cfg.solver.solvers:
                cfg.solver.solvers[lv].device = 'cpu'
        cfg.world.max_episode_steps = 10 ** 7                      # one long life: no truncation between walks
        world_cfg = OmegaConf.create(OmegaConf.to_container(cfg.world, resolve=True))
        transform = {'pixels': pe.img_transform(cfg), 'goal': pe.img_transform(cfg)}
        process = pe._build_eval_process_from_policy_normalizer(cfg, model=None)
        self.policy = pe._build_policy(cfg, process, transform, model=None)
        self.solver = self.policy.solver
        img = int(cfg.eval.img_size)
        self.world = swm.World(**{**world_cfg, 'num_envs': 1}, image_shape=(img, img))
        self.world.set_policy(self.policy)
        self.env = self.world.envs.unwrapped.envs[0]
        e = self.env
        while e is not None:                                        # seed every settle (random actions while settling)
            if getattr(e, 'action_space', None) is not None:
                e.action_space.seed(settle_seed)
            e = getattr(e, 'env', None)
        self.loco = self._find('settled_info_from_xy').__self__
        self.budget, self.tol, self.log = budget, tol, log if log is not None else []
        self.world.reset(seed=seed)
        self.xy = {k: np.asarray(self.loco.env.ij_to_xy(ij), float) for k, ij in PLACE_IJ.items()}
        self.ex = {k: [self.loco.settled_info_from_xy(self.xy[k], render_pixels=True) for _ in range(n_exemplars)]
                   for k in PLACE_IJ}
        self.ex_z = {k: [self._encode(i['pixels'], i) for i in v] for k, v in self.ex.items()}
        self.rng = np.random.default_rng(seed)
        self.place = None
        self.steps_total = 0

    # ------------------------------------------------------------------ helpers
    def _find(self, method):
        e = self.env
        while e is not None:
            if hasattr(e, method):
                return getattr(e, method)
            e = getattr(e, 'env', None)
        raise AttributeError(method)

    @staticmethod
    def _proprio(info):
        return np.concatenate([info['qpos'][2:], info['qvel']]).astype(np.float32)

    def _encode(self, pixels, info):
        """z1, z2, z3 of one frame with H-JEPA's encoders (exemplar latents)."""
        d = {'pixels': np.asarray(pixels)[None, None], 'goal': np.asarray(pixels)[None, None],
             'proprio': self._proprio(info)[None, None], 'goal_proprio': self._proprio(info)[None, None]}
        with self.torch.no_grad():
            out = self.policy._prepare_info(d)
            emb = self.solver._encode_all_levels(out, key='pixels')
        return {k: v[0, -1].float().cpu().numpy() for k, v in emb.items() if k.startswith('embed_')}

    @staticmethod
    def _pname(k):
        return PLACES[k] if isinstance(k, (int, np.integer)) else f'cell{tuple(int(x) for x in k)}'

    def cur_xy(self):
        return np.asarray(self.loco.env.get_xy(), float)

    def nearest_place(self, xy=None):
        xy = self.cur_xy() if xy is None else xy
        d = {k: float(np.linalg.norm(xy - p)) for k, p in self.xy.items() if k in PLACE_IJ}   # places only
        k = min(d, key=d.get)
        return k, d[k]

    def latent_place(self):
        """v2 check: nearest exemplar of the current frame in z3 (not used for decisions)."""
        px = self.world.infos['pixels'][0, -1]
        info = dict(qpos=self.loco.env.data.qpos.copy(), qvel=self.loco.env.data.qvel.copy())
        z = self._encode(px, info)['embed_3']
        d = {k: min(float(np.linalg.norm(z - e['embed_3'])) for e in v) for k, v in self.ex_z.items()}
        return min(d, key=d.get)

    # ------------------------------------------------------------------ the two operations System 2 uses
    def place_at(self, k):
        """Start of a game: put the ant, settled, at place k (only ever called once per game)."""
        info = self.loco.settled_info_from_xy(self.xy[k])
        self.loco.env.set_state(info['qpos'], info['qvel'])
        zero = np.zeros(self.world.envs.action_space.shape, dtype=np.float32)
        self.world.envs.unwrapped._autoreset_envs = np.zeros((1,))         # a reset to H mid-game must not autoreset
        self.world.states, _, _, _, self.world.infos = self.world.envs.step(zero)   # fresh frame of the new pose
        self.place = k

    def route(self, src: int, dst: int):
        """Checkpoints: the places H-JEPA is aimed at, in order. The four places form a star around H (the junction),
        so a walk between two of C, A, B goes through H. Without checkpoints the walk aims straight at dst."""
        if self.checkpoints and src != 0 and dst != 0:
            return [0, dst]
        return [dst]

    def _leg(self, dst, frames, path):
        """Aim H-JEPA at one exemplar of place dst until it gets there or the budget runs out."""
        ex = self.ex[dst][int(self.rng.integers(len(self.ex[dst])))]
        goal_step = {'goal': np.asarray(ex['pixels'])[None, None], 'goal_proprio': self._proprio(ex)[None, None],
                     'goal_xy': np.asarray(ex['xy'], np.float32)[None, None]}
        self._find('set_navigation_goal')(goal_xy=self.xy[dst])
        self.policy.reset()
        self.policy.eval_budget = self.budget
        reached, steps = False, 0
        with self.torch.enable_grad():
            for steps in range(1, self.budget + 1):
                self.world.infos.update(deepcopy(goal_step))
                self.world.envs.unwrapped._autoreset_envs = np.zeros((1,))   # also before: a failed leg can leave it set
                self.world.step()
                self.world.envs.unwrapped._autoreset_envs = np.zeros((1,))
                if steps % self.frame_every == 0:
                    frames.append(np.array(self.world.infos['pixels'][0, -1]))
                    path.append(self.cur_xy().tolist())
                if bool(self.world.terminateds[0]) or np.linalg.norm(self.cur_xy() - self.xy[dst]) < self.tol:
                    reached = True
                    break
        return reached, steps, np.asarray(ex['pixels'], np.uint8)

    def walk(self, src: int, dst: int) -> int:
        """One System 2 move "go to dst": one or more legs (checkpoints). Returns where the ant really is."""
        if src == dst:
            return dst
        t0 = time.time()
        frames, path = [np.array(self.world.infos['pixels'][0, -1])], [self.cur_xy().tolist()]
        legs, goals, cuts, reached, steps = [], [], [], False, 0
        for leg_dst in self.route(src, dst):
            ok, n, g = self._leg(leg_dst, frames, path)
            steps += n
            legs.append(dict(to=self._pname(leg_dst), reached=ok, steps=n))
            goals.append(g); cuts.append(len(frames))
            reached = ok
            if not ok:
                break
        self.steps_total += steps
        frames.append(np.array(self.world.infos['pixels'][0, -1])); path.append(self.cur_xy().tolist())
        self.walks.append(dict(frames=np.stack(frames).astype(np.uint8), path=np.array(path, np.float32),
                               goal=goals[-1], goals=np.stack(goals), cuts=np.array(cuts)))
        arrived = dst if reached else self.nearest_place()[0]
        self.log.append(dict(src=PLACES[src], dst=PLACES[dst], reached=reached, arrived=PLACES[arrived], steps=steps,
                             legs=legs, seconds=round(time.time() - t0, 1),
                             xy=[round(float(x), 2) for x in self.cur_xy()], latent_place=PLACES[self.latent_place()]))
        self.place = arrived
        if not reached and getattr(self, 'resettle_on_fail', False):
            self.place_at(arrived)                                     # a stuck ant is put back, settled, at its nearest place
            self.log[-1]['resettled'] = PLACES[arrived]
        return arrived

    def save_map(self, path):
        """What System 2 holds: per place, the exemplar frames, their xy and latents z1-z3."""
        d = {}
        for k in PLACE_IJ:
            d[f'{PLACES[k]}_frames'] = np.stack([np.asarray(i['pixels'], np.uint8) for i in self.ex[k]])
            d[f'{PLACES[k]}_xy'] = np.stack([np.asarray(i['xy'], np.float32) for i in self.ex[k]])
            for lv in ('embed_1', 'embed_2', 'embed_3'):
                if lv in self.ex_z[k][0]:
                    d[f'{PLACES[k]}_{lv}'] = np.stack([z[lv].reshape(-1) for z in self.ex_z[k]])
            d[f'{PLACES[k]}_centre'] = self.xy[k].astype(np.float32)
        np.savez_compressed(path, **d)

    def save_walks(self, path):
        np.savez_compressed(path, **{f'walk{i:03d}_{k}': v for i, w in enumerate(self.walks) for k, v in w.items()})

    def close(self):
        self.world.close()
