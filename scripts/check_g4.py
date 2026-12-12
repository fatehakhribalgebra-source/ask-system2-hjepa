"""Gate G4: does a clean checkout reproduce the reported System 2 numbers exactly?

  python scripts/check_g4.py            # pytest + G5 gate + R0 T-maze table (64 games) + 4 three-ball games per condition
  python scripts/check_g4.py --full     # also all 64 three-ball games per condition (about 2 min per game per core)
  python scripts/check_g4.py --skip-pytest

Three checks, each must PASS:
  1. pytest (tests/)
  2. G5: the symbolic game (D) and the same game played through the MuJoCo ant T-maze (V) give bit-identical
     JSON for every game: fig4/reversal/random schedules (4 games each) and the R0 schedule (64 games).
  3. R0 (agents alone, perfect walker): every per-game record matches results/friston_games/R0_2026-12-08 exactly
     (wall-clock 'seconds' ignored), and so does every summary number.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.friston_games import gate_g5_tmaze as G  # noqa: E402
from experiments.friston_games.run_agents import run_game  # noqa: E402

R0 = ROOT / "results" / "friston_games" / "R0_2026-12-08"
TMAZE = ["known", "learn", "learn_soph", "noig", "noig_soph", "dlearn", "dlearn90"]
THREEBALL = ["full", "no_models", "states_only", "none"]


def check_pytest() -> bool:
    print("== 1. pytest", flush=True)
    return subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT).returncode == 0


def check_g5(workers: int, tmp: str) -> bool:
    print("== 2. G5 gate (D vs V bit-identical)", flush=True)
    jobs = [(v, s, g, "perfect", 0.2, tmp) for v in G.VARIANTS for s in G.DEFAULT_SCHEDULES.split(",") for g in range(4)]
    jobs += [(v, "r0", g, "perfect", 0.2, tmp) for v in ("tmaze_known", "tmaze_learn", "tmaze_learn_soph") for g in range(64)]
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(G.job, jobs))
    same = sum(r["identical"] for r in res)
    failed = sum(r.get("walks_failed", 0) for r in res)
    ok = same == len(res) and failed == 0
    print(f"   {same}/{len(res)} identical, {failed} failed walks, {time.time() - t:.0f} s ->", "PASS" if ok else "FAIL")
    return ok


def strip(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k != "seconds"}


def check_r0(workers: int, tmp: str, threeball_games: int) -> bool:
    print("== 3. R0 agents-alone table vs 8 Dec 2026", flush=True)
    ok = True
    plan = [("tmaze", c, 64) for c in TMAZE] + [("threeball", c, threeball_games) for c in THREEBALL]
    for game, cond, n in plan:
        if n == 0:
            continue
        ref = json.loads((R0 / f"{game}_{cond}_p0" / "summary.json").read_text())
        s = ref["summary"]
        jobs = [(game, cond, g, s["trials"], 0.0, s["gamma"], tmp, "final") for g in range(n)]
        t = time.time()
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(run_game, jobs))
        bad = [g for g, (a, b) in enumerate(zip(res, ref["games"])) if strip(a) != strip(b)]
        line = f"   {game:9s} {cond:11s} {n - len(bad)}/{n} games identical"
        if game == "tmaze" and n == 64:
            got = {k: round(sum(r[k] for r in res) / n, 4) for k in ("food", "arm_correct", "cue_first")}
            line += f"  food {got['food']} (ref {s['food']}) cue-first {got['cue_first']} (ref {s['cue_first']})"
            bad += [k for k in got if got[k] != s[k]]
        line += f"  {time.time() - t:.0f} s"
        print(line, "PASS" if not bad else "FAIL", flush=True)
        ok &= not bad
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="all 64 three-ball games per condition")
    ap.add_argument("--threeball-games", type=int, default=4)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--skip-pytest", action="store_true")
    a = ap.parse_args()
    tb = 64 if a.full else a.threeball_games
    with tempfile.TemporaryDirectory() as tmp:
        results = {}
        if not a.skip_pytest:
            results["pytest"] = check_pytest()
        results["G5"] = check_g5(a.workers, tmp)
        results["R0"] = check_r0(a.workers, tmp, tb)
    print("== G4:", " ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in results.items()))
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
