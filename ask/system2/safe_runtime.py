# Copied from system2/safe_runtime.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Resource limits for every training / eval job on machine B (2 Dec 2026, after the freeze).

Use at the top of a script, before building models or loaders:

    from ask.system2.safe_runtime import apply_limits, loader_kwargs, open_array, Checkpointer, StepMeter
    apply_limits()                                   # threads, GPU memory fraction
    dl = DataLoader(ds, batch_size=bs, **loader_kwargs(num_workers=2))
    arr = open_array("data/x.npy")                   # memory-mapped, never loaded whole
    ck = Checkpointer("data/runs/foo/ckpt.pt", every_min=15)
    state = ck.load()                                # resume if a checkpoint exists
    meter = StepMeter("logs/jobs/foo.meter.json")
    for step in ...:
        ...; meter.step()
        ck.maybe_save(lambda: {"step": step, "model": m.state_dict(), "opt": opt.state_dict()})

Limits (user rules, 2 Dec): DataLoader num_workers <= 2 and persistent_workers=False (on Windows each
worker is a full copy of the process); torch threads = cpu_count - 2 (capped by the CPU affinity the
launcher sets); GPU memory fraction 0.85 (the same GPU drives the screen); data memory-mapped or streamed;
a checkpoint at least every 15 minutes, written atomically, and every run resumes from it.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

MAX_WORKERS = 2
GPU_FRACTION = 0.85


def _affinity_count() -> int:
    try:
        import psutil
        return len(psutil.Process().cpu_affinity())
    except Exception:
        return os.cpu_count() or 1


def cpu_threads() -> int:
    return max(1, min((os.cpu_count() or 1) - 2, _affinity_count()))


def apply_limits(gpu_fraction: float = GPU_FRACTION, verbose: bool = True) -> dict:
    n = cpu_threads()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, str(n))
    info = {"threads": n}
    try:
        import torch
        torch.set_num_threads(n)
        try:
            torch.set_num_interop_threads(2)
        except RuntimeError:
            pass  # only settable once, before any parallel work
        if torch.cuda.is_available():
            # Cap by what is actually free now (minus 1 GB headroom), not only 85 % of the card: on Windows an
            # over-committed GPU spills into system RAM (WDDM), which nearly froze machine B on 2 Dec.
            fracs = []
            for d in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(d)
                f = max(0.05, min(gpu_fraction, (free - 2**30) / total))
                torch.cuda.set_per_process_memory_fraction(f, d)
                fracs.append(round(f, 3))
            info["gpu_fraction"] = fracs[0] if len(fracs) == 1 else fracs
    except ImportError:
        pass
    try:
        import psutil
        p = psutil.Process()
        if os.name == "nt" and p.nice() == psutil.NORMAL_PRIORITY_CLASS:
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # in case the job was not started by run_safe.ps1
        info["affinity"] = len(p.cpu_affinity())
    except Exception:
        pass
    if verbose:
        print(f"[safe_runtime] limits: {info}", flush=True)
    return info


def loader_kwargs(num_workers: int = MAX_WORKERS, pin_memory: bool = True, **extra) -> dict:
    """DataLoader kwargs with the worker cap enforced."""
    nw = max(0, min(int(num_workers), MAX_WORKERS))
    kw = {"num_workers": nw, "persistent_workers": False, "pin_memory": pin_memory}
    if nw > 0:
        kw["prefetch_factor"] = extra.pop("prefetch_factor", 2)
    kw.update(extra)
    kw["persistent_workers"] = False
    return kw


def clamp_workers(n) -> int:
    return max(0, min(int(n), MAX_WORKERS))


def open_array(path):
    """np.load with mmap_mode='r' (a .npz cannot be memory-mapped: store big arrays as .npy)."""
    import numpy as np
    path = str(path)
    if path.endswith(".npz"):
        raise ValueError(f"{path}: .npz cannot be memory-mapped; save big arrays as .npy")
    return np.load(path, mmap_mode="r")


class Checkpointer:
    """Atomic periodic checkpoints (tmp file + os.replace) with resume. Keeps the previous one as .prev."""

    def __init__(self, path, every_min: float = 15.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.every = every_min * 60.0
        self.last = time.monotonic()

    def exists(self) -> bool:
        return self.path.exists()

    def load(self, map_location="cpu"):
        import torch
        for p in (self.path, self.path.with_suffix(self.path.suffix + ".prev")):
            if p.exists():
                try:
                    state = torch.load(p, map_location=map_location, weights_only=False)
                    print(f"[safe_runtime] resumed from {p}", flush=True)
                    return state
                except Exception as e:  # a torn file: fall back to the previous one
                    print(f"[safe_runtime] could not read {p}: {e}", flush=True)
        return None

    def save(self, state) -> None:
        import torch
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        torch.save(state, tmp)
        if self.path.exists():
            os.replace(self.path, self.path.with_suffix(self.path.suffix + ".prev"))
        os.replace(tmp, self.path)
        self.last = time.monotonic()
        print(f"[safe_runtime] checkpoint saved: {self.path}", flush=True)

    def maybe_save(self, state_fn, force: bool = False) -> bool:
        if force or time.monotonic() - self.last >= self.every:
            self.save(state_fn() if callable(state_fn) else state_fn)
            return True
        return False


class StepMeter:
    """Peak process RAM (incl. children), peak torch GPU memory and step time, written to a JSON file."""

    def __init__(self, out=None, every_sec: float = 30.0):
        self.out = Path(out) if out else None
        self.every = every_sec
        self.t0 = self.t_last = self.t_write = time.perf_counter()
        self.n = 0
        self.times = []
        self.peak_rss = 0.0

    def _rss_gb(self) -> float:
        try:
            import psutil
            p = psutil.Process()
            procs = [p] + p.children(recursive=True)
            return sum(q.memory_info().rss for q in procs if q.is_running()) / 2**30
        except Exception:
            return 0.0

    def step(self) -> None:
        t = time.perf_counter()
        self.times.append(t - self.t_last)
        self.t_last = t
        self.n += 1
        if t - self.t_write >= self.every:
            self.write()

    def summary(self) -> dict:
        self.peak_rss = max(self.peak_rss, self._rss_gb())
        d = {"steps": self.n, "elapsed_s": round(time.perf_counter() - self.t0, 1), "peak_rss_gb": round(self.peak_rss, 2)}
        if self.times:
            ts = sorted(self.times[1:] or self.times)  # first step includes warm-up
            d["step_s_median"] = round(ts[len(ts) // 2], 4)
            d["step_s_mean"] = round(sum(ts) / len(ts), 4)
        try:
            import torch
            if torch.cuda.is_available():
                d["gpu_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                d["gpu_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        except ImportError:
            pass
        return d

    def write(self) -> dict:
        d = self.summary()
        self.t_write = time.perf_counter()
        if self.out:
            self.out.parent.mkdir(parents=True, exist_ok=True)
            self.out.write_text(json.dumps(d, indent=1))
        return d
