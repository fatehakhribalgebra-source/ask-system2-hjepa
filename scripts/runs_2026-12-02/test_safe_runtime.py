"""Checks for system2/safe_runtime.py (run: python scripts/runs_2026-12-02/test_safe_runtime.py)."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

from system2.safe_runtime import Checkpointer, StepMeter, apply_limits, loader_kwargs, open_array

info = apply_limits()
assert info["threads"] == max(1, min(os.cpu_count() - 2, info.get("affinity", os.cpu_count()))), info
assert torch.get_num_threads() == info["threads"]
assert info.get("gpu_fraction") == 0.85

kw = loader_kwargs(num_workers=8)
assert kw["num_workers"] == 2 and kw["persistent_workers"] is False, kw
kw = loader_kwargs(num_workers=4, persistent_workers=True)
assert kw["persistent_workers"] is False, kw

with tempfile.TemporaryDirectory() as d:
    np.save(f"{d}/a.npy", np.arange(10))
    a = open_array(f"{d}/a.npy")
    assert isinstance(a, np.memmap) and a[3] == 3
    del a  # release the mapping before the folder is removed (Windows)

    ck = Checkpointer(f"{d}/ck.pt", every_min=15)
    assert ck.load() is None
    assert ck.maybe_save({"step": 1}) is False          # not due yet
    assert ck.maybe_save({"step": 1}, force=True) is True
    ck.save({"step": 2})
    assert ck.load()["step"] == 2
    Path(f"{d}/ck.pt").write_bytes(b"torn")            # a crash mid-write of the main file
    assert ck.load()["step"] == 1                       # falls back to .prev

m = StepMeter()
for _ in range(3):
    m.step()
s = m.summary()
assert s["steps"] == 3 and s["peak_rss_gb"] > 0
print("safe_runtime OK:", info, s)
