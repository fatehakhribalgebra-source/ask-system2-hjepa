"""Freeze the queue's running evaluation (psutil suspend, nothing is lost), run commands one after another on a free GPU,
then always let the evaluation go on.   python scripts/runs_2026-12-03/paused_runs.py <file with one command per line>
"""
import subprocess
import sys

import psutil

cmds = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
held = []
try:
    for p in psutil.process_iter(["name", "cmdline"]):
        if (p.info["name"] or "").lower() == "python.exe" and any("eval_s2.py" in c for c in (p.info["cmdline"] or [])):
            p.suspend(); held.append(p); print("paused", p.pid, " ".join(p.info["cmdline"][1:]), flush=True)
    for c in cmds:
        print("RUN", c, flush=True)
        r = subprocess.run(c.split())
        print("exit", r.returncode, flush=True)
finally:
    for p in held:
        try:
            p.resume(); print("resumed", p.pid, flush=True)
        except psutil.NoSuchProcess:
            print("gone", p.pid, flush=True)
