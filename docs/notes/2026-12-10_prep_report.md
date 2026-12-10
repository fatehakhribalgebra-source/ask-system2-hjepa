# Prep report, 10 Dec 2026 (branch `prep-2026-12-10`)

Run sheet: `docs/protocol/MACHINE_RUNSHEET_2026-12-10.md`. Protocol: `docs/protocol/PROTOCOL_FINAL_cue_food_tmaze.md`.

## Setup

**Machine**

| item | value |
|---|---|
| OS | Windows 11 Education 10.0.26100 |
| RAM | 31.1 GB |
| **60 % budget** | **18 GB** (peak for everything running together) |
| CPU | 16 logical cores |
| GPU | NVIDIA GeForce RTX 5070 Ti (also AMD Radeon integrated) |
| Free disk | C: 166 GB |
| WSL | not installed at start of session |

**Done**
- Repo cloned to `%USERPROFILE%\code\ask-system2-hjepa`, branch `prep-2026-12-10` created from `main` (5404e61).
- `docs/protocol/`: protocol, run sheet, `psi_both.png` committed and pushed (a04abfb).
- `C:\Users\TP130289\.wslconfig` written: `memory=18GB`, `swap=8GB` (takes effect once WSL2 is installed).

**Deviation from the run sheet: no WSL2, Job Object cap instead**
- WSL2 cannot be installed: the account (`techlab\tp130289`) is not a local administrator, and both `wsl --install`
  and `winget install Microsoft.WSL` are refused (0x80073d28, admin required). The `.wslconfig` is written but unused.
- Replacement hard cap: `tools/capped.py` runs any command inside a **Windows Job Object** with a memory limit on the
  whole process tree (default 18 GB). Overflow → `MemoryError` / the job dies; Windows is untouched. No admin needed.
  It also sets `JAX_PLATFORMS=cpu`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, and prints the measured peak
  (`PEAK_MEMORY_GB`, private memory of all child processes, sampled every 0.2 s).
- Tested: 0.5 GB under a 1 GB cap passes; 3 GB under a 1 GB cap → `MemoryError`; a grandchild's 1.2 GB on top of the
  parent's 0.6 GB under a 1.5 GB cap → refused (cap covers the whole tree); peak reads 1.51 GB for a 1.5 GB allocation
  and 1.78 GB for parent 0.6 + grandchild 1.2.
- **Rule from here on: every heavy or long job is started through `tools/capped.py`.**

**Python**
- Python 3.12 (`C:\Program Files\Python312`), venv `.venv` in the repo (git-ignored).
- Installed: `ogbench mujoco gymnasium h5py hdf5plugin imageio[ffmpeg] psutil jax[cpu] flax optax pywin32`.
  Versions: mujoco 4.1.0, jax 0.12.1 (CPU device only).
- torch not installed (only needed at T6).

**Rendering check**
- Native Windows, default MuJoCo GL backend (GLFW/WGL on the RTX 5070 Ti); no `MUJOCO_GL=egl` needed here.
- OGBench ant arena, `back` camera: 64 px and 224 px frames are correct (looked at them).
- Speed, 1 process: about 2000 env steps/s including the pixel render at both 64 and 224 px. That is about 20× the protocol's CPU figure, so collection will be far faster than planned; worker count still to be set from T4's measured peak.
- Peak memory of that one process: 0.90 GB.

**Open**
- `model_overview.png` was not among the downloaded files, so it is not in `docs/protocol/` yet. The protocol links to it.

**Notes on the design files**
- `psi_both.png` shows the balls under the ant at the arm ends; protocol 5b puts them 1 m beyond the arm-end cell. Check in T1.
- The start view in `psi_both.png` shows no cue; T1 must show it.
- Run sheet T2 says 21 episodes (7 per arm) but the pass mark is "≥ 18/20". Use ≥ 19/21 (same ~90 % bar) unless told otherwise.
