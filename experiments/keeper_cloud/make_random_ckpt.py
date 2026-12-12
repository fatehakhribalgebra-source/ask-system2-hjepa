"""CPU timing only (12 Dec, cloud): an UNTRAINED ant_hjepa_l3 with the released architecture, saved in the released
checkpoint layout, so the planner's cost per step can be timed where the real weights cannot be downloaded.
Its plans are meaningless; never use it for results.

  python experiments/keeper_cloud/make_random_ckpt.py --out data/ckpts/ant/ant_hjepa_l3/random/ant_hjepa_l3_object.ckpt
"""
import argparse, os, pathlib, sys
import numpy as np, torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
HJ = ROOT / 'H-JEPA' / 'h_jepa'
sys.path.insert(0, str(HJ))
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
if not OmegaConf.has_resolver("eval"):
    OmegaConf.register_new_resolver("eval", eval)
from hjepa_utils import create_world_model  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
os.environ.setdefault('HJEPA_HOME', str(ROOT / 'data'))
with initialize_config_dir(config_dir=str(HJ / 'config' / 'train'), version_base=None):
    cfg = compose(config_name='ant_hjepa_l3')
torch.manual_seed(0)
model, _ = create_world_model(cfg)
# unit normaliser: ant proprio = qpos[2:] (13) + qvel (14); action 8; xy 2
dims = dict(proprio=27, action=8, xy=2, qpos=15, qvel=14)
art = {'format': 'lejepa_training_normalizer_v1',
       'stats': {k: {'mean': np.zeros(d, np.float32), 'std': np.ones(d, np.float32), 'count': 1} for k, d in dims.items()},
       'metadata': {'dataset_name': 'random_timing_only', 'columns': list(dims), 'std_ddof': 1}}
model.normalizer_artifact = art
for j in model.jepas[1:]:                       # upper levels plan from a queue of latent actions: fill with noise
    d = int(getattr(j, 'action_queue_size', 0) or 0)
    if d:
        ad = next(int(m.out_features) for m in reversed(list(j.action_encoder.modules())) if isinstance(m, torch.nn.Linear)) if hasattr(j, 'action_encoder') else 4
        j._buffers['latent_action_queue'] = torch.randn(min(d, 4000), ad)
out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
torch.save(model, out); torch.save(art, out.parent / 'normalizer.pt')
print('params', sum(p.numel() for p in model.parameters()) / 1e6, 'M ->', out)
