"""A real arm starts only when spent start tokens are kept in the station's own store (A06).

The ledger of spent tokens (``SPENT``) is process-wide and bound to the first ``Platform``'s database. A station
whose records live in another database would spend its tokens where its own records never see them, so a restart
against its own database would take a spent token again. System 0 refuses such a start; its API is unchanged.
"""

import time

import pytest

from rplat.adapters.robot.fake import FakeArm
from rplat.platform import Platform
from rplat.safety import SPENT, GateRefused, SafetyLimits, System0
from rplat.schema import StartToken, new_id
from rplat.station.loop import own_store


class BenchArm(FakeArm):
    """Not a fake (no FAKE = True of its own), so System 0 treats it as a real arm."""


def real_s0(station_id, ws):
    arm = BenchArm()
    arm.connect()
    return System0(
        arm, SafetyLimits.from_equipment(arm.equipment(), watchdog_s=0.5), station_id=station_id, workspace_id=ws
    )


def token(station_id, ws):
    now = time.time_ns()
    return StartToken(
        workspace_id=ws,
        station_id=station_id,
        member_id=new_id("mem"),
        method="station_button",
        issued_at_ns=now - 1,
        expires_at_ns=now + 30_000_000_000,
    )


def test_unbound_spent_tokens_refuse_a_real_start():
    sta, ws = new_id("sta"), new_id("ws")
    with pytest.raises(GateRefused, match="memory only"):
        real_s0(sta, ws).start(token(sta, ws))


def test_a_station_in_the_bound_store_starts_and_one_in_another_store_does_not(tmp_path):
    a = Platform.ephemeral(tmp_path / "a")  # binds SPENT to a's database
    b = Platform.ephemeral(tmp_path / "b")  # a second database: SPENT stays where it is
    ws = new_id("ws")
    ours, theirs, unnamed = new_id("sta"), new_id("sta"), new_id("sta")
    own_store(a.meta, ours)
    own_store(b.meta, theirs)

    s0 = real_s0(ours, ws)
    s0.start(token(ours, ws))
    s0.stop()

    with pytest.raises(GateRefused, match="another store"):
        real_s0(theirs, ws).start(token(theirs, ws))
    with pytest.raises(GateRefused, match="has not named the store"):
        real_s0(unnamed, ws).start(token(unnamed, ws))


def test_a_refused_start_spends_no_token(tmp_path):
    Platform.ephemeral(tmp_path / "a")
    b = Platform.ephemeral(tmp_path / "b")
    sta, ws = new_id("sta"), new_id("ws")
    own_store(b.meta, sta)
    tok = token(sta, ws)
    with pytest.raises(GateRefused):
        real_s0(sta, ws).start(tok)
    assert not SPENT.is_used(tok.id)


def test_a_simulated_arm_needs_no_store(tmp_path):
    from rplat import slots

    arm = slots.create("robot", "sim6")
    arm.connect()
    s0 = System0(
        arm,
        SafetyLimits.from_equipment(arm.equipment(), watchdog_s=0.5),
        station_id=new_id("sta"),
        workspace_id=new_id("ws"),
    )
    s0.start()
    s0.stop()


@pytest.mark.parametrize(
    "alias,allowed", [("dotdot", True), ("symlink_same", True), ("second", False), ("symlink_other", False)]
)
def test_the_store_is_the_database_not_the_path_that_names_it(tmp_path, alias, allowed):
    Platform.ephemeral(tmp_path / "a")  # binds SPENT
    (tmp_path / "b").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "a", target_is_directory=True)
    (tmp_path / "wrong").symlink_to(tmp_path / "b", target_is_directory=True)
    home = {
        "dotdot": tmp_path / "a" / ".." / "a",
        "symlink_same": tmp_path / "alias",
        "second": tmp_path / "b",
        "symlink_other": tmp_path / "wrong",
    }[alias]
    p = Platform.ephemeral(home)
    sta, ws = new_id("sta"), new_id("ws")
    own_store(p.meta, sta)
    tok = token(sta, ws)
    s0 = real_s0(sta, ws)
    try:
        s0.start(tok)
        started = True
    except GateRefused:
        started = False
    finally:
        s0.stop()
    assert started is allowed
    assert SPENT.is_used(tok.id) is allowed
