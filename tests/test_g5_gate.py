# Gate G5 (11 Dec): the T-maze agents give bit-identical trial records whether their outcomes come from the game
# master (D) or from the perception module reading the MuJoCo ant T-maze (V), scripted perfect walker.
# The full gate (48 runs + 192 R0 runs) is scripts/check_g4.py.
import pytest

pytest.importorskip("ogbench")
from experiments.friston_games import gate_g5_tmaze as G  # noqa: E402


@pytest.mark.parametrize("variant", ["tmaze2016", "tmaze_known", "tmaze_learn_soph"])
def test_g5_identical_one_game(variant, tmp_path):
    res = G.job((variant, "fig4", 0, "perfect", 0.2, str(tmp_path)))
    assert res["identical"], res
    assert res["walks_failed"] == 0


def test_g5_negative_control_detects_swapped_cues(tmp_path, monkeypatch):
    # Swap perception's two cue labels (red <-> amber): V must stop matching D, so the gate can fail.
    from ask.system2 import perception
    orig = perception.OraclePerception.raw

    def swapped(info):
        p, cue, rew, vis = orig(info)
        return p, {0: 0, 1: 2, 2: 1}[cue], rew, vis
    monkeypatch.setattr(perception.OraclePerception, "raw", staticmethod(swapped))
    res = G.job(("tmaze_known", "fig4", 0, "perfect", 0.2, str(tmp_path)))
    assert not res["identical"]
    assert res["V"]["food"] < res["D"]["food"]
