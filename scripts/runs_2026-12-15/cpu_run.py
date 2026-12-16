"""Run a GPU script on CPU without editing it (15 Dec 2026, cloud run): .cuda() stays on CPU, autocast("cuda") is off,
map_location "cuda" -> cpu, device strings "cuda" -> cpu.
python scripts/runs_2026-12-15/cpu_run.py experiments/pointmaze_ego/food_game_plan.py <args>"""
import contextlib
import runpy
import sys

import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
torch.cuda.is_available = lambda: False
torch.autocast = lambda *a, **k: contextlib.nullcontext()
torch.cuda.amp.autocast = lambda *a, **k: contextlib.nullcontext()
_load, _to, _mto = torch.load, torch.Tensor.to, torch.nn.Module.to


def _dev(x):
    return "cpu" if isinstance(x, str) and x.startswith("cuda") else torch.device("cpu") if isinstance(x, torch.device) and x.type == "cuda" else x


torch.load = lambda *a, **k: _load(*a, **{**k, "map_location": "cpu"})
torch.Tensor.to = lambda self, *a, **k: _to(self, *map(_dev, a), **{kk: _dev(v) for kk, v in k.items()})
torch.nn.Module.to = lambda self, *a, **k: _mto(self, *map(_dev, a), **{kk: _dev(v) for kk, v in k.items()})
for name in ("zeros", "ones", "tensor", "arange", "randn", "rand", "full", "empty", "eye", "linspace"):
    f = getattr(torch, name)
    setattr(torch, name, (lambda f: lambda *a, **k: f(*a, **{kk: _dev(v) if kk == "device" else v for kk, v in k.items()}))(f))
torch.set_num_threads(int(__import__("os").environ.get("THREADS", "4")))
sys.argv = sys.argv[1:]
sys.path.insert(0, ".")
runpy.run_path(sys.argv[0], run_name="__main__")
