"""Crash test of the PointMaze Keeper walker without gym, DINOv2 or the lab checkpoint: a stub JEPA (latent = a fixed
random map of the picture), a stub simulator (a point that moves by the action, walls ignored, pictures that show where
it is and the screen colour) and a stub slow level. Checks the game, screens, place graph, takeover and resume plumbing,
not the planner. python -m experiments.keeper_cloud.smoke_pointmaze"""
import sys
import types

import numpy as np
import torch

R = np.random.default_rng(0)
P = torch.as_tensor(R.normal(size=(3 * 28 * 28 + 4, 384)).astype(np.float32) / 40)


class Jepa:
    def __init__(self, tag):
        self.dv, self.W = 'cpu', None
        self.am, self.as_ = torch.zeros(2), torch.ones(2)

    def see(self, pics, states):
        x = torch.as_tensor(np.asarray(pics)[:, ::8, ::8].astype(np.float32) / 255).flatten(1)
        return torch.cat([x, torch.as_tensor(np.asarray(states, np.float32))], 1)[:, None, None]

    def vis(self, z):
        return z[:, -1, 0] @ P

    def steer(self, tok, target, memo=None, steps=30, mode='all'):
        st = tok[0, 0, 0, -4:-2].numpy()
        best = min(((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)),
                   key=lambda d: float(((self.vis(self._tok(st + 0.5 * np.array(d))) - target) ** 2).sum()))
        return np.tile(np.array(best, float), (1, 5, 1)) * 0.1, None

    def _tok(self, xy):
        return self.see(SIM.image(xy)[None], np.r_[xy, 0, 0][None])


class Sim:
    def set_maze(self, w):
        pass

    def image(self, xy, ball=True):
        img = np.full((224, 224, 3), 200, np.uint8)
        i, j = (np.clip(np.asarray(xy), -0.5, 7.5) / 8 * 224).astype(int)
        img[max(0, i - 12):i + 12, max(0, j - 12):j + 12] = (20, 20, 20)
        return img

    def rollout(self, state, acts):
        out = [np.asarray(state, float)]
        for a in acts:
            out.append(np.r_[out[-1][:2] + a, a])
        return np.stack(out)


SIM = Sim()
pw = types.ModuleType('play_world'); pw.Jepa, pw.MID = Jepa, -0.2
mm = types.ModuleType('many_mazes'); mm.Sim = lambda: SIM; mm.grid_of = lambda rows: np.array([[c == '#' for c in r] for r in rows])
ev = types.ModuleType('eval_s2'); ev.SlowPlanner = None
for n, m in (('play_world', pw), ('many_mazes', mm), ('eval_s2', ev)):
    sys.modules['experiments.pointmaze_ts.' + n] = m

from experiments.friston_games import play_on_ant  # noqa: E402

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'results/keeper_cloud/smoke_pm'
    common = ['--world', 'pointmaze', '--game', 'threeball', '--game-seed', '22', '--screens', '--takeover', '--s1', 'l1',
              '--refit-every', '2', '--cap', '25']
    sys.argv = ['x', *common, '--trials', '3', '--check-screens', '20', '--out', out]
    play_on_ant.main()
    sys.argv = ['x', *common, '--trials', '5', '--out', out + '_resume', '--resume-from', out + '/trials.json']
    play_on_ant.main()
