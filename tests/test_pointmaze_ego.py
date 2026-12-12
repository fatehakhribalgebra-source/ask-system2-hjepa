# First-person PointMaze Large (12 Dec): reset, step, render and seeded object placement.
import numpy as np
import pytest

pytest.importorskip("mujoco")
from ask.envs.pointmaze_ego.world import EgoMaze  # noqa: E402


@pytest.fixture(scope="module")
def env():
    e = EgoMaze(size=64)
    yield e
    if hasattr(e, "close"):
        e.close()


def test_reset_step_render(env):
    env.reset(seed=1, obj_seed=2)
    out = env.step([1.0, 0.0])
    img = env.render()
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8
    assert img.std() > 0          # not a black frame
    assert isinstance(out, tuple)


def test_object_placement_is_seeded(env):
    env.reset(seed=1, obj_seed=7)
    a = env.render().copy()
    env.reset(seed=1, obj_seed=7)
    b = env.render()
    assert np.array_equal(a, b)
