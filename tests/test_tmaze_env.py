# Copied from tests/test_tmaze_env.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""T1 checks for the 11 Dec env: places, cue at C, food p = 0.98, absorbing A/B, colour game, zero actions."""
import os
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ask.envs.tmaze.tmaze_env import (EAT_STEPS, ENTER_STEPS, PLACE_IJ, PLACES, WRONG_STEPS, ball_xy,  # noqa: E402
                                  ij_to_xy, make_tmaze_env, place_of)


@pytest.fixture(scope="module")
def env():
    e = make_tmaze_env(size=64)
    yield e
    e.close()


def teleport(env, xy):
    env.set_xy(np.asarray(xy, float))
    mujoco.mj_forward(env.model, env.data)


def run_still(env, n):
    infos, term = [], False
    for _ in range(n):
        _, _, term, _, info = env.step(np.ones(8) * 0.3)
        infos.append(info)
        if term:
            break
    return infos, term


def test_places():
    for p, ij in PLACE_IJ.items():
        assert place_of(ij_to_xy(ij)) == p
    assert place_of(ij_to_xy((5, 3))) is None and place_of(ij_to_xy((1, 3))) is None


def test_start_at_H_and_info(env):
    _, info = env.reset(seed=0, options=dict(game="tmaze", cue="red", context="B"))
    assert PLACES[info["place"]] == "H"
    assert info["cue_id"] == 0 and info["context"] == 2 and info["outcome"] == -1
    assert np.linalg.norm(info["xy"] - ij_to_xy(PLACE_IJ["H"])) < 1.5


def test_cue_geoms_at_C(env):
    env.reset(seed=0, options=dict(game="tmaze", cue="amber", context="A"))
    m = env.model
    for c in ("red", "amber"):
        assert np.allclose(m.geom_pos[m.geom(f"cue_{c}").id][:2], ij_to_xy(PLACE_IJ["C"]) + [0, 1.0])
    assert m.geom_rgba[m.geom("cue_amber").id, 3] == 1 and m.geom_rgba[m.geom("cue_red").id, 3] == 0


def test_food_probability(env):
    shown = 0
    for s in range(1000):
        env.reset(seed=s, options=dict(game="tmaze", cue="red", context="A"))
        shown += env.food_arm == "left"
        assert env.food_arm in (None, "left")
    assert 960 <= shown <= 995          # p = 0.98 -> 980 +- 4.4


def test_absorbing_food(env):
    env.reset(seed=1, options=dict(game="tmaze", cue="red", context="A", food_shown=True))
    teleport(env, ij_to_xy(PLACE_IJ["A"]))
    infos, term = run_still(env, ENTER_STEPS + EAT_STEPS + 5)
    assert term and len(infos) == ENTER_STEPS + EAT_STEPS
    assert infos[-1]["outcome"] == 1 and infos[-1]["chosen_ball"] == 0
    eat = [i for i in infos if i["eating"]]
    assert len(eat) == EAT_STEPS + 1           # the step that starts eating is flagged too
    assert all(np.all(i["action"] == 0) for i in eat[1:])


def test_absorbing_no_food(env):
    env.reset(seed=1, options=dict(game="tmaze", cue="red", context="A", food_shown=True))
    teleport(env, ij_to_xy(PLACE_IJ["B"]))
    infos, term = run_still(env, ENTER_STEPS + WRONG_STEPS + 5)
    assert term and infos[-1]["outcome"] == 0 and infos[-1]["chosen_ball"] == 2
    ring = [i for i in infos if i["no_food"]]
    assert len(ring) == WRONG_STEPS + 1 and all(np.all(i["action"] == 0) for i in ring[1:])


def test_baited_but_not_shown(env):
    env.reset(seed=1, options=dict(game="tmaze", cue="red", context="A", food_shown=False))
    teleport(env, ij_to_xy(PLACE_IJ["A"]))
    infos, term = run_still(env, ENTER_STEPS + WRONG_STEPS + 5)
    assert term and infos[-1]["outcome"] == 0 and infos[-1]["context"] == 0 and infos[-1]["food_arm"] == -1


def test_C_and_H_not_absorbing(env):
    env.reset(seed=1, options=dict(game="tmaze", cue="red", context="A"))
    teleport(env, ij_to_xy(PLACE_IJ["C"]))
    infos, term = run_still(env, 40)
    assert not term and PLACES[infos[-1]["place"]] == "C"


def test_colour_rule(env):
    env.reset(seed=2, options=dict(game="colour", ball_colours=("red", "green", "blue"), outcome="rule"))
    teleport(env, ball_xy("centre"))                 # centre green -> centre is correct
    infos, term = run_still(env, ENTER_STEPS + EAT_STEPS + 5)
    assert term and infos[-1]["outcome"] == 1 and infos[-1]["chosen_ball"] == 1
    env.reset(seed=2, options=dict(game="colour", ball_colours=("red", "green", "blue"), outcome="rule"))
    teleport(env, ball_xy("left"))
    infos, term = run_still(env, ENTER_STEPS + WRONG_STEPS + 5)
    assert term and infos[-1]["outcome"] == 0


def test_seeded_reset(env):
    a = env.reset(seed=7, options=dict(game="tmaze"))[1]["xy"]
    b = env.reset(seed=7, options=dict(game="tmaze"))[1]["xy"]
    assert np.array_equal(a, b)
