import pytest

from _helpers.eval_world import World


@pytest.fixture
def world():
    return World()
