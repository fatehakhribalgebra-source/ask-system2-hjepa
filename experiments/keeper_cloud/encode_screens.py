# Encode the game's colour screens (arg 2 'long_f05' = many-maze model, no head)
# Encode the game's colour screens (red, green, blue ball views, white 'correct') with the same fast-level encoder the
# game used, and check the pipeline by re-encoding saved place frames. Writes screens_fast.npz. No rollouts.
import sys, pathlib, numpy as np, torch
from experiments.pointmaze_ts.play_world import Jepa
from experiments.pointmaze_ts.train_levels import Level
from system2.friston_games.pointmaze_walker import SCREEN_RGB
res = sys.argv[1]
wm = sys.argv[2] if len(sys.argv) > 2 else None   # 'long_f05' = the many-maze model, raw latent (no level head), as game 4 played
J = Jepa(wm)
if wm is None:
    st = torch.load(pathlib.Path('checkpoints/ts_levels/fast_K1_D384_lam30.pt'), map_location='cpu', weights_only=False)
    head = Level(10, D=st['args']['D'], hist=2).head
    head.load_state_dict({k[5:]: v.float() for k, v in st['model'].items() if k.startswith('head.')}); head.to(J.dv).eval().requires_grad_(False)
else:
    head = lambda z: z
d = np.load(f'{res}/keeper_ticks.npz'); m = np.load(f'{res}/map.npz')
enc = lambda px, s: head(J.vis(J.see(np.asarray(px, np.uint8)[None], s[None]))).cpu().numpy()[0]
s0 = np.r_[d['qpos'][0], d['qvel'][0]]; s1 = np.r_[d['qpos'][300], d['qvel'][300]]
# check: saved place latent vs re-encoded frame (state of a random tick: proprio is cut off before the head)
chk = float(np.linalg.norm(enc(m['H_frames'][0], s0) - m['H_z'][0]) / np.linalg.norm(m['H_z'][0]))
out = {}
for k in ('red', 'green', 'blue', 'white'):
    px = np.broadcast_to(np.array(SCREEN_RGB[k], np.uint8), (224, 224, 3)).copy()
    a, b = enc(px, s0), enc(px, s1); out[k] = a
    print(k, 'state change', round(float(np.linalg.norm(a - b) / np.linalg.norm(a)), 6))
np.savez(f'{res}/screens_fast.npz', **out)
print('recheck of saved H latent, rel err', round(chk, 5))
