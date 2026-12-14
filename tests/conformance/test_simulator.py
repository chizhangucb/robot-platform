"""Simulator conformance: builds a working robot; parameters and rollouts when declared."""
import numpy as np
import pytest
from harness import lacks, needs, slot_targets
from robot_checks import check_robot_basics

from rplat.slots import Robot, Unsupported

pytestmark = slot_targets("simulator")


@pytest.fixture
def built(adapter):
    robot = adapter.build(adapter.example_scene())
    assert isinstance(robot, Robot)
    return robot


def test_builds_a_robot_that_passes_the_robot_basics(built):
    check_robot_basics(built)


def test_params(adapter, built):
    needs(adapter, "params")
    names = adapter.param_names(built)
    assert names
    with pytest.raises(KeyError):
        adapter.set_params(built, {"no_such_param": 1.0})


def test_rollout_is_repeatable_and_shaped(adapter, built):
    needs(adapter, "rollout")
    dof = built.equipment().dof
    cmds = np.linspace(0, 0.3, 10)[:, None] * np.ones(dof)
    scene = adapter.example_scene()
    a = adapter.rollout_joints(scene, {}, cmds, np.zeros(dof), 0.01)
    b = adapter.rollout_joints(scene, {}, cmds, np.zeros(dof), 0.01)
    assert a.shape == (10, dof) and np.all(np.isfinite(a)) and np.array_equal(a, b)


@pytest.mark.parametrize("cap", ["params", "rollout"])
def test_undeclared_capabilities_are_refused(adapter, built, cap):
    lacks(adapter, cap)
    with pytest.raises(Unsupported):
        if cap == "params":
            adapter.param_names(built)
        else:
            adapter.rollout_joints(adapter.example_scene(), {}, np.zeros((1, 1)), np.zeros(1), 0.01)
