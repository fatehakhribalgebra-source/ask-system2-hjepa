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

**Open**
- `model_overview.png` was not among the downloaded files, so it is not in `docs/protocol/` yet. The protocol links to it.
- WSL2 (Ubuntu) must be installed before any heavy job (run sheet rule 0.2: hard memory cap). Needs admin and may need a reboot.
- Python 3.12 env and packages: to be installed inside WSL.

**Notes on the design files**
- `psi_both.png` shows the balls under the ant at the arm ends; protocol 5b puts them 1 m beyond the arm-end cell. Check in T1.
- The start view in `psi_both.png` shows no cue; T1 must show it.
- Run sheet T2 says 21 episodes (7 per arm) but the pass mark is "≥ 18/20". Use ≥ 19/21 (same ~90 % bar) unless told otherwise.
