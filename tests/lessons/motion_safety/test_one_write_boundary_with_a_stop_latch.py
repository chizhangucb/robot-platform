"""Lesson: one write boundary with a stop latch."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rplat.safety import StopLatched
from rplat.slots import Identity

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rules"))
import rules_lib  # noqa: E402

MARKED = frozenset({"act", "reset_scene", "set_torque", "torque_leader", "sync_to", "write_output"})


def test_a_second_write_path_fails_the_rules_check(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    loop = tmp_path / "src/rplat/station/loop.py"
    loop.parent.mkdir(parents=True)
    loop.write_text("def tick(robot, policy, obs):\n    robot.act(policy.infer(obs))\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    assert rules_lib.motor_write_findings(tmp_path, MARKED, {}) == [
        "rule motor-write: src/rplat/station/loop.py:2 uses act; only rplat.safety (System 0) may"
    ]


def test_nothing_moves_while_latched_and_only_a_person_clears_it(system0, robot):
    s0 = system0()
    s0.start()
    s0.latch.set("stop button")
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6))
    with pytest.raises(PermissionError):
        s0.clear_latch(Identity(subject="exp-1", kind="agent"))
    assert s0.latched and robot.sent == []
