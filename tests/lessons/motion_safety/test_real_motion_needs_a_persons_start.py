"""Lesson: motion needs a person's start at the bench (ADR 0005). Start tokens are single use and expire."""

import time

import pytest

from rplat.adapters.robot.fake import FakeArm
from rplat.safety import GateRefused, SafetyLimits, System0
from rplat.schema import StartToken, new_id


class BenchArm(FakeArm):
    """Not a fake (no FAKE = True of its own), so System 0 treats it as a real arm."""


def test_a_real_arm_does_not_start_without_a_token_and_a_token_starts_it_once():
    arm = BenchArm()
    arm.connect()
    sta, ws = new_id("sta"), new_id("ws")
    s0 = System0(arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=0.5), station_id=sta, workspace_id=ws)
    with pytest.raises(GateRefused, match="start token"):
        s0.start()
    now = time.time_ns()
    tok = StartToken(
        workspace_id=ws,
        station_id=sta,
        member_id=new_id("mem"),
        method="station_button",
        issued_at_ns=now - 1,
        expires_at_ns=now + 30_000_000_000,
    )
    s0.start(tok)
    s0.stop()
    with pytest.raises(GateRefused, match="already used"):
        s0.start(tok)
