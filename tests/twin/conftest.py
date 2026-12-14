import pytest

from rplat.twin.scene import Scene, scene_from_sim6


@pytest.fixture(scope="session")
def sim6_scene() -> Scene:
    return scene_from_sim6()
