# Copied from tests/test_random_objects.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Random object placement (11 Dec, user: the cue and food must not stay in one place) on both layouts."""
import numpy as np
import pytest

from ask.envs.tmaze.tmaze_env import (ENTER_STEPS, EAT_STEPS, OBJ_JITTER, PLACES, WRONG_STEPS, make_tmaze_env)

_ENVS = {}


def env_for(layout):
    if layout not in _ENVS:
        _ENVS[layout] = make_tmaze_env(size=64, layout=layout)
    return _ENVS[layout]


def free_cells(env):
    return {tuple(int(v) for v in c) for c in np.argwhere(env.maze_map == 0)}


def start_cell(env, seed):
    cells = sorted(free_cells(env))
    return cells[np.random.default_rng(seed).integers(len(cells))]


def put_ant(env, xy):
    env.data.qpos[:2] = xy
    env.data.qvel[:] = 0


@pytest.mark.parametrize("layout", ["tmaze", "medium"])
@pytest.mark.parametrize("game", ["tmaze", "colour"])
def test_objects_move_between_episodes(layout, game):
    env = env_for(layout)
    seen = []
    for seed in range(12):
        init = start_cell(env, seed)
        _, info = env.reset(seed=seed, options=dict(game=game, random_objects=True, init_ij=init))
        o = info["obj_xy"]
        rows = [0, 1, 2] if game == "tmaze" else [3, 4, 5]
        assert np.isfinite(o[rows]).all() and np.isnan(np.delete(o, rows, axis=0)).all()
        cells = [env.xy_to_ij(o[r]) for r in rows]
        assert len(set(cells)) == 3, "each object in its own cell"
        assert all(c in free_cells(env) for c in cells) and init not in cells
        for r, c in zip(rows, cells):
            assert np.all(np.abs(o[r] - np.array(env.ij_to_xy(c))) <= OBJ_JITTER + 1e-6)
        seen.append(tuple(cells))
    assert len(set(seen)) >= 10, "object cells should differ from episode to episode"


def test_same_seed_same_layout_and_game_draws_unchanged():
    env = env_for("tmaze")
    _, a = env.reset(seed=5, options=dict(game="tmaze", random_objects=True))
    _, b = env.reset(seed=5, options=dict(game="tmaze", random_objects=True))
    assert np.array_equal(a["obj_xy"], b["obj_xy"], equal_nan=True)
    _, fixed = env.reset(seed=5, options=dict(game="tmaze"))
    assert (a["cue_id"], a["context"], a["food_arm"]) == (fixed["cue_id"], fixed["context"], fixed["food_arm"])
    assert not fixed["random_objects"] and a["random_objects"]


@pytest.mark.parametrize("layout", ["tmaze", "medium"])
@pytest.mark.parametrize("shown", [True, False])
def test_food_spot_entry_at_random_position(layout, shown):
    env = env_for(layout)
    _, info = env.reset(seed=3, options=dict(game="tmaze", random_objects=True, context="A", food_shown=shown,
                                             init_ij=start_cell(env, 3)))
    spot = info["obj_xy"][1]                       # A = left food spot
    put_ant(env, spot)
    eat = wrong = 0
    done = False
    for _ in range(ENTER_STEPS + EAT_STEPS + 5):
        _, _, done, _, info = env.step(np.zeros(8))
        eat += info["eating"]
        wrong += info["wrong"]
        if done:
            break
    assert done
    assert (eat > 0) == shown and (wrong > 0) == (not shown)
    assert info["chosen_ball"] == 0


@pytest.mark.parametrize("layout", ["tmaze", "medium"])
def test_ball_touch_and_places_follow_objects(layout):
    env = env_for(layout)
    _, info = env.reset(seed=8, options=dict(game="colour", random_objects=True, outcome="random",
                                             init_ij=start_cell(env, 8)))
    ball = info["obj_xy"][5]                       # right ball
    put_ant(env, ball)
    _, _, _, _, info = env.step(np.zeros(8))
    assert PLACES[info["place"]] == "B"            # the right ball's cell is place B this episode
    done = False
    for _ in range(ENTER_STEPS + EAT_STEPS + 5):
        _, _, done, _, info = env.step(np.zeros(8))
        if done:
            break
    assert done and info["chosen_ball"] == 2 and info["outcome"] in (0, 1)


def test_medium_layout_is_ogbench_medium():
    env = env_for("medium")
    assert env.layout == "medium" and env.maze_map.shape == (8, 8)
    _, info = env.reset(seed=0, options=dict(game="tmaze", init_ij=(1, 1)))
    assert info["layout"] == 1 and info["random_objects"]       # medium defaults to random objects
