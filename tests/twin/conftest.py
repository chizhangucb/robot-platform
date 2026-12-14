import pytest

from rplat.twin.scene import Scene, scene_from_sim6


@pytest.fixture(scope="session")
def sim6_scene() -> Scene:
    return scene_from_sim6()


@pytest.fixture(scope="session")
def trial_scene(sim6_scene) -> Scene:
    """sim6's scene with the time step the push trials run at (the stand-in real station publishes it): the cell's own
    2 ms is refused by the trial runner by name."""
    from rplat.adapters.robot import _sim6_trials as real

    return sim6_scene.with_value("physics.timestep_s", real.REAL_TIMESTEP_S, "measured", "standin-measurements-1")
