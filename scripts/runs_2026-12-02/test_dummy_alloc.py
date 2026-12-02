"""Dummy job for testing watchdog.ps1 / run_safe.ps1: allocates RAM in steps (and optionally GPU memory),
then holds it. Usage: python test_dummy_alloc.py --ram-gb 1.5 --step-gb 0.25 --hold 120 [--gpu-gb 2]"""
import argparse
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--ram-gb", type=float, default=1.5)
ap.add_argument("--step-gb", type=float, default=0.25)
ap.add_argument("--gpu-gb", type=float, default=0.0)
ap.add_argument("--hold", type=float, default=120)
a = ap.parse_args()

print(f"pid {os.getpid()} python {sys.executable}", flush=True)
try:
    import psutil
    p = psutil.Process()
    print(f"priority {p.nice()} affinity {p.cpu_affinity()}", flush=True)
except ImportError:
    pass
bufs = []
got = 0.0
while got < a.ram_gb:
    bufs.append(bytearray(int(a.step_gb * 2**30)))  # bytearray is zero-filled -> committed
    got += a.step_gb
    print(f"allocated {got:.2f} GB", flush=True)
    time.sleep(2)
if a.gpu_gb > 0:
    import torch
    x = torch.empty(int(a.gpu_gb * 2**30), dtype=torch.uint8, device="cuda")
    x.fill_(1)
    print(f"allocated {a.gpu_gb} GB on GPU", flush=True)
time.sleep(a.hold)
print("done, exiting normally", flush=True)
