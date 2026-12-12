# Agents alone (R0, 8 Dec): the T-maze agents replay the stored per-game numbers exactly.
# The full table (all 64 games, three-ball too) is checked by scripts/check_g4.py.
import json
from pathlib import Path

import pytest

from experiments.friston_games.run_agents import run_game

R0 = Path(__file__).resolve().parents[1] / "results" / "friston_games" / "R0_2026-12-08"


@pytest.mark.parametrize("cond", ["known", "learn", "learn_soph", "noig", "dlearn90"])
@pytest.mark.parametrize("g", [0, 1, 2])
def test_tmaze_game_matches_r0(cond, g, tmp_path):
    stored = json.loads((R0 / f"tmaze_{cond}_p0" / "summary.json").read_text())
    s = stored["summary"]
    want = next(x for x in stored["games"] if x["game"] == g)
    got = run_game(("tmaze", cond, g, s["trials"], 0.0, s["gamma"], str(tmp_path), "final"))
    for k in ("food", "arm_correct", "cue_first"):
        assert got[k] == want[k], (k, got[k], want[k])
