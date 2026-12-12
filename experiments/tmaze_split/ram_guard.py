# Copied from tools/ram_guard.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Run a command under a RAM watchdog (for GPU training on Windows, where the Job Object cap of experiments/tmaze_split/capped.py fails).

Why: experiments/tmaze_split/capped.py limits *committed* memory. CUDA on Windows commits far more virtual memory than it uses, so a
training run under an 18 GB commit cap failed with "paging file too small" (10 Dec smoke test). Yesterday's machine
froze because host RAM ran out. This guard watches what actually matters, twice a second:
  - the command's process tree resident memory (working set, all processes together) > --cap-gb  -> kill the tree
  - the machine's available RAM < --min-free-gb                                                -> kill the tree
Killing the tree frees its memory at once; Windows itself never runs out. The guard runs at high priority so it keeps
working when the machine is busy. It logs peak tree RAM, minimum free RAM and peak GPU memory (nvidia-smi) and
writes a line per minute to --log.

    .venv-hjepa\\Scripts\\python.exe tools\\ram_guard.py --cap-gb 18 --min-free-gb 5 --log run.log -- python main_hjepa.py ...
"""
import argparse
import os
import subprocess
import sys
import time

import psutil


def tree(p):
    try:
        return [p] + p.children(recursive=True)
    except psutil.Error:
        return [p]


def rss_gb(procs):
    t = 0
    for q in procs:
        try:
            t += q.memory_info().rss
        except psutil.Error:
            pass
    return t / 2**30


def gpu_used_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.strip().splitlines()[0]) / 1024
    except Exception:
        return float("nan")


def kill_tree(procs):
    for q in reversed(procs):
        try:
            q.kill()
        except psutil.Error:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-gb", type=float, default=18.0, help="kill if the command's tree RSS exceeds this")
    ap.add_argument("--min-free-gb", type=float, default=5.0, help="kill if the machine's available RAM drops below")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--log", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command given")
    try:
        psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
    except Exception:
        pass
    logf = open(a.log, "a", buffering=1) if a.log else None

    def log(msg):
        line = f"[ram_guard {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if logf:
            logf.write(line + "\n")

    env = dict(os.environ, JAX_PLATFORMS=os.environ.get("JAX_PLATFORMS", "cpu"),
               XLA_PYTHON_CLIENT_PREALLOCATE="false")
    p = subprocess.Popen(cmd, env=env)
    root = psutil.Process(p.pid)
    log(f"started pid {p.pid}: cap {a.cap_gb} GB tree RSS, min free {a.min_free_gb} GB; "
        f"RAM total {psutil.virtual_memory().total / 2**30:.1f} GB")
    peak, min_free, peak_gpu, killed, t_last = 0.0, 1e9, 0.0, None, 0.0
    while p.poll() is None:
        procs = tree(root)
        r = rss_gb(procs)
        free = psutil.virtual_memory().available / 2**30
        peak, min_free = max(peak, r), min(min_free, free)
        if r > a.cap_gb or free < a.min_free_gb:
            killed = f"tree RSS {r:.2f} GB > cap {a.cap_gb}" if r > a.cap_gb else f"free RAM {free:.2f} GB < {a.min_free_gb}"
            log(f"KILLING the command: {killed}")
            kill_tree(procs)
            break
        now = time.time()
        if now - t_last >= 60:
            g = gpu_used_gb()
            peak_gpu = max(peak_gpu, g) if g == g else peak_gpu
            log(f"tree RSS {r:.2f} GB (peak {peak:.2f}), free RAM {free:.1f} GB (min {min_free:.1f}), GPU {g:.2f} GB "
                f"(peak {peak_gpu:.2f}), {len(procs)} processes")
            t_last = now
        try:
            p.wait(timeout=a.interval)
        except subprocess.TimeoutExpired:
            pass
    rc = p.wait()
    log(f"PEAK_TREE_RSS_GB={peak:.2f} MIN_FREE_RAM_GB={min_free:.1f} PEAK_GPU_GB={peak_gpu:.2f} exit {rc}"
        + (f" KILLED: {killed}" if killed else ""))
    sys.exit(rc if not killed else 99)


if __name__ == "__main__":
    main()
