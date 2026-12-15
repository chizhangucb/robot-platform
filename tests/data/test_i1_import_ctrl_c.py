"""CHI-994: a second Ctrl-C while an interrupted import cleans up waits for the cleanup, then lands as one
interrupt, so the command prints its one nothing-was-imported line and nothing is left for a sweep. The first test
fails on origin/main 7f49f18 (the second Ctrl-C stops the cleanup part way and the journal is left behind)."""
from __future__ import annotations

import re
import shutil
import signal

import pytest
import rplat.data.gate as gate
import rplat.data.source_ingest as ingest
from import_helpers import write_dataset
from rplat.data.index import Index
from test_import_crash_points import HZ, PROV, ep, target


@pytest.fixture
def ctrl_c(monkeypatch):
    """Ctrl-C as a terminal sends it: SIGINT to this process, with Python's own handler in place. The first comes
    in the gate (the import is interrupted), the second in the cleanup's first ``rmtree``."""
    prev = signal.signal(signal.SIGINT, signal.default_int_handler)
    sent = []

    def first(*a, **k):
        sent.append("gate")
        signal.raise_signal(signal.SIGINT)
        raise AssertionError("the first Ctrl-C did not land")

    real = shutil.rmtree

    def second(*a, **k):
        if len(sent) == 1:
            sent.append("cleanup")
            signal.raise_signal(signal.SIGINT)
        return real(*a, **k)

    monkeypatch.setattr(gate, "gate_session", first)
    monkeypatch.setattr(shutil, "rmtree", second)
    yield sent
    signal.signal(signal.SIGINT, prev)


def test_a_second_ctrl_c_during_cleanup_waits_for_it(tmp_path, ctrl_c):
    raw = tmp_path / "raw"
    outcome: dict = {}
    with pytest.raises(KeyboardInterrupt):
        ingest.import_sessions([ep(), ep()], target(raw), PROV, Index(tmp_path / "index"), nominal_hz=HZ,
                               outcome=outcome)
    assert ctrl_c == ["gate", "cleanup"]
    assert outcome["committed"] is False and not ingest._OPEN
    assert not list(raw.glob("*.mcap")), "the second Ctrl-C stopped the cleanup part way"
    assert not (raw / ".imports").exists(), "the second Ctrl-C left the import's journal behind"
    assert not list(raw.glob(".staging-*"))


def test_the_command_prints_one_line_and_leaves_nothing(tmp_path, monkeypatch, ctrl_c):
    from rplat.cli import build_app
    from typer.testing import CliRunner

    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    ds = write_dataset(tmp_path / "ds", episodes=2, frames=40)
    r = CliRunner().invoke(build_app(), ["import", "lerobot", str(ds)])
    out = re.sub(r"\x1b\[[0-9;]*m", "", r.output)
    assert ctrl_c == ["gate", "cleanup"]
    assert r.exit_code == 130, out
    assert [x for x in out.splitlines() if x.strip()] == [
        "interrupted: nothing was imported (what was written is removed, now or by the next import or rebuild)"]
    assert "Traceback" not in out
    raw = home / "sessions"
    assert not list(raw.glob("*.mcap")) and not (raw / ".imports").exists()


def test_a_ctrl_c_held_outside_the_main_thread_is_a_no_op():
    import threading

    got = []
    t = threading.Thread(target=lambda: got.append(_enter_and_leave()))
    t.start()
    t.join()
    assert got == [True]


def _enter_and_leave() -> bool:
    with ingest.ctrl_c_held():
        return True
