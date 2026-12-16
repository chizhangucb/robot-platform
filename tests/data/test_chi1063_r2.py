"""CHI-1063 / CHI-1008, final review round of PR 88 (Codex, on 2cc4fa0): two rights leaks.

- B1. An unclear licence a raw ``episode_start`` states (``N0NE``, ``ɴᴏɴᴇ``, ``noné``) is indexed with no mark, and
  the training gate (``version_problem``) read marks and decision rows but never the stated licence, so a
  ``TrainingView`` served its frames with nobody having decided anything. Now one check of a stated licence
  (``rights.stated_licence_problem``) runs in every gate that reads one, whatever wrote it.
- B2. The freshness retry of round 1 ran with no generation check of its own, so a row written during the retry
  was missed and all three entry points allowed where a fresh check refuses. Now an allow is returned only while
  the generation it was read at is still the current one, fresh reads included, a bounded number of tries
  (``rights.settled``), then refused.
"""
from unittest.mock import patch

import pytest
from dataset_helpers import EpSpec, World
from export_helpers import allow, decide_license, side_door_license

from rplat.data import rights as R
from rplat.data.export.base import export_decision
from rplat.data.loader import training_view
from rplat.data.revision import RevisionRefused, training_licence_problems
from rplat.data.session import SessionWriter
from rplat.schema import Episode
from rplat.schema.ids import new_id

UNCLEAR_STATED = ["N0NE", "ɴᴏɴᴇ", "noné", "社内ライセンス", "n/a", "tbd", "other"]


def _raw_world(tmp_path, licence):
    """One captured episode whose raw ``episode_start`` states ``licence`` (the path an outside writer takes)."""
    world = World(tmp_path / "w")
    real = SessionWriter.begin_episode

    def begin(self, *a, **kw):
        return real(self, *a, **(kw | {"license": licence}))

    with patch.object(SessionWriter, "begin_episode", begin):
        (eid,) = world.add([EpSpec(lead=2, move=4, trail=2)], name="raw")
    return world, eid


# ---------------------------------------------------------------- B1: a stated licence is checked by every gate


@pytest.mark.parametrize("lic", UNCLEAR_STATED, ids=repr)
def test_an_unclear_licence_a_raw_file_states_never_trains(tmp_path, lic):
    world, eid = _raw_world(tmp_path, lic)
    assert world.index.episode(eid).rights.license == lic  # indexed as stated, no mark
    rev = world.revise([{"step": "curate"}]).revision
    why = R.licence_problem(world.ds, eid)
    assert why == f"episode {eid}: rights are unknown (license is {lic!r}) in the index"
    assert training_licence_problems(world.ds, rev)
    with pytest.raises(RevisionRefused, match="rights are unknown"):
        list(training_view(world.ds, rev).frames())


def test_a_clear_raw_licence_still_trains(tmp_path):
    world, eid = _raw_world(tmp_path, "MIT")
    rev = world.revise([{"step": "curate"}]).revision
    assert R.licence_problem(world.ds, eid) is None and training_licence_problems(world.ds, rev) == []
    assert len(list(training_view(world.ds, rev).frames())) > 0


def test_a_recorded_decision_over_an_unclear_raw_licence_trains(tmp_path):
    world, eid = _raw_world(tmp_path, "N0NE")
    decide_license(world.index, world.platform.meta, eid, "internal")
    world.ds.refresh()
    assert R.licence_problem(world.ds, eid) is None


@pytest.mark.parametrize("store", ["index", "meta"])
@pytest.mark.parametrize("lic", ["N0NE", "noné", "n/a"], ids=repr)
def test_every_copy_stating_an_unclear_licence_is_refused_for_use(tmp_path, store, lic):
    world, eid = _raw_world(tmp_path, "MIT")
    e = world.index.episode(eid)
    copy = e.model_copy(update={"rights": e.rights.model_copy(update={"license": lic})})
    assert R.version_problem(world.ds, store, copy) == f"rights are unknown (license is {lic!r})"


def test_the_one_stated_licence_check():
    assert R.stated_licence_problem(None) is None  # captured here: no licence, trains with none
    assert R.stated_licence_problem("MIT") is None
    for lic in UNCLEAR_STATED:
        assert R.stated_licence_problem(lic) == f"rights are unknown (license is {lic!r})"
    e = Episode(workspace_id=new_id("ws"), session_id=new_id("ses"), station_id=new_id("sta"), index=0)
    assert R.export_rights_problem(e, "lerobot") == "rights are unknown (license is None)"  # the export still needs one


# ---------------------------------------------------------------- B2: an allow stands only at its generation


ENTRIES = {
    "licence_problem": lambda w, eid, read: R.licence_problem(w.ds, eid, read) is None,
    "export_problem": lambda w, eid, read: R.export_problem(w.ds, eid, "lerobot", set(), read) is None,
    "export_decision": lambda w, eid, read: export_decision(w.ds, eid, "lerobot", read)["allowed"],
}


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path / "w")
    (w.eid,) = w.add([EpSpec(lead=2, move=4, trail=2)], name="s")
    allow(w, [w.eid], ("lerobot",), license="internal")
    return w


def _write_on_reads(monkeypatch, write, *, skip=None, times=1):
    """Run ``write`` right after a read takes its tables (not ``skip``), ``times`` times: a writer that lands
    between the read and the allow."""
    real = R.RightsRead._table
    left = [times]

    def table(self):
        fresh = self._rows is None
        got = real(self)
        if fresh and self is not skip and left[0]:
            left[0] -= 1
            write()
        return got

    monkeypatch.setattr(R.RightsRead, "_table", table)


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_row_written_during_the_retry_is_never_allowed_past(world, monkeypatch, entry):
    """Codex's probe: the shared read is stale, the retry reads fresh, and a licence row lands during the retry."""
    shared = R.RightsRead(world.ds)
    assert R.licence_problem(world.ds, world.eid, shared) is None
    world.index.add_label(world.eid, "label", "new-generation")
    _write_on_reads(monkeypatch, lambda: side_door_license(world.index, world.eid, "internal",
                                                           member_id="mem_unrecorded"), skip=shared)
    assert ENTRIES[entry](world, world.eid, shared) is False
    assert R.licence_problem(world.ds, world.eid) is not None


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_row_written_during_a_fresh_call_is_never_allowed_past(world, monkeypatch, entry):
    _write_on_reads(monkeypatch, lambda: side_door_license(world.index, world.eid, "internal",
                                                           member_id="mem_unrecorded"))
    assert ENTRIES[entry](world, world.eid, None) is False


@pytest.mark.parametrize("entry", ENTRIES)
def test_rights_that_never_hold_still_are_refused(world, monkeypatch, entry):
    """A harmless row written after every read: each allow is read at a generation already gone. Refused after
    ``SETTLE_TRIES`` tries, named."""
    n = [0]

    def write():
        n[0] += 1
        world.index.add_label(world.eid, "label", f"churn-{n[0]}")

    _write_on_reads(monkeypatch, write, times=10_000)
    assert ENTRIES[entry](world, world.eid, None) is False
    assert n[0] == R.SETTLE_TRIES
    monkeypatch.undo()
    assert R.licence_problem(world.ds, world.eid) is None  # held still: allowed


def test_the_unsettled_refusal_is_named(world, monkeypatch):
    _write_on_reads(monkeypatch, lambda: world.index.add_label(world.eid, "label", "x"), times=10_000)
    why = R.licence_problem(world.ds, world.eid)
    assert why == R.unsettled(world.eid) and "changed while they were read" in why
    d = export_decision(world.ds, world.eid, "lerobot")
    assert d["allowed"] is False and d["reason"] == R.unsettled(world.eid)


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_write_that_settles_before_the_last_try_is_allowed(world, monkeypatch, entry):
    """Two harmless writes, then quiet: decided again and allowed (the bound is a ceiling, not a refusal)."""
    _write_on_reads(monkeypatch, lambda: world.index.add_label(world.eid, "label", "x"), times=2)
    assert ENTRIES[entry](world, world.eid, None) is True
