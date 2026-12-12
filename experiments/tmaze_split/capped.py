# Copied from tools/capped.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Run a command under a hard memory cap (Windows Job Object), and report its peak memory.

Stands in for the run sheet's WSL2 .wslconfig cap on machines without admin rights:
the job's total committed memory (the command and all its children) is limited, so an
overflow kills only the job, never Windows.

    .venv\\Scripts\\python.exe tools\\capped.py [--cap-gb 18] -- python envs\\tmaze\\collect.py ...

At the end it prints `PEAK_JOB_MEMORY_GB=<x>` (peak of the whole job, all processes together).
Also sets JAX_PLATFORMS=cpu and XLA_PYTHON_CLIENT_PREALLOCATE=false for the child.
"""
import argparse
import os
import subprocess
import sys

import win32api
import win32con
import win32job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-gb", type=float, default=18.0, help="hard cap for the whole job (default 18 = 60%% of 31 GB)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command given")

    job = win32job.CreateJobObject(None, "")
    info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    info["BasicLimitInformation"]["LimitFlags"] |= (
        win32job.JOB_OBJECT_LIMIT_JOB_MEMORY | win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    )
    info["JobMemoryLimit"] = int(a.cap_gb * 1024**3)
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)

    env = dict(os.environ)
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    # Put this launcher in the job first: every child is then created inside it (no start-up race).
    win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
    p = subprocess.Popen(cmd, env=env)

    # Peak of what was actually used: sample the job's committed memory (all processes) every 0.2 s.
    # (The job's own PeakJobMemoryUsed also counts refused requests, so it overstates after a MemoryError.)
    import psutil
    peak_used = 0
    while p.poll() is None:
        total = 0
        try:
            root = psutil.Process(p.pid)
            procs = [root] + root.children(recursive=True)
        except psutil.Error:
            procs = []
        for q in procs:  # one process exiting mid-sample must not void the others
            try:
                total += q.memory_info().private
            except psutil.Error:
                pass
        peak_used = max(peak_used, total)
        try:
            p.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            pass
    rc = p.returncode
    print(f"PEAK_MEMORY_GB={peak_used / 1024**3:.2f} (sampled every 0.2 s, child processes; "
          f"cap {a.cap_gb} GB, exit code {rc})", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
