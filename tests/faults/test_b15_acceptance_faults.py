"""B15 fault injection on the acceptance report (``rplat.eval.acceptance``, ``rplat accept``): a station that is not
enrolled, a bar nobody set, fakes not allowed, a config for another station, a checkpoint no comparison confirmed, a
number whose chain is broken, a document that cannot be put in place or is interrupted while it is, a document
changed after it was written, and a twin whose record or saved fit does not check. Each is refused, left out or
recorded as what it is, by name; nothing is signed off on it."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rplat.eval import acceptance as acc
from rplat.eval.regression import RegressionSuite
from rplat.improve.round import Number
from rplat.platform import Platform
from rplat.schema import Event, TrialPlan, new_id

SUITE = RegressionSuite(cases=2, episode_s=6.0, min_success=0.01)


def cli(*args: str, home: Path, fakes: bool = True):
    from rplat.cli import build_app

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RPLAT_HOME", str(home))
        if fakes:
            mp.setenv("RPLAT_ALLOW_FAKES", "1")
        return CliRunner().invoke(build_app(), list(args))


@pytest.fixture(scope="module")
def started(tmp_path_factory):
    """A home whose sim6 has only a starting point: two takes, a smoke fit, promoted with no comparison."""
    from rplat.api.local_owner import ensure_local_owner
    from rplat.cli.demo import starter_recipe
    from rplat.data.index import Index
    from rplat.improve.round import start_station
    from rplat.safety import reset_stations
    from rplat.station.discovery import SimWiring
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    home = tmp_path_factory.mktemp("b15") / "home"
    p = Platform.ephemeral(home)
    with Index(p.home / "index").locked():
        member = ensure_local_owner(p.meta)
    reset_stations()
    start_station(
        p,
        member_id=member,
        workspace_id=LOCAL_WORKSPACE_ID,
        recipe=starter_recipe(),
        episodes=2,
        episode_s=6.0,
        allow_fakes=True,
        wiring=SimWiring(station="sim6"),
    )
    reset_stations()
    return home


@pytest.fixture
def home(started, tmp_path):
    dst = tmp_path / "home"
    shutil.copytree(started, dst)
    return dst


def report_of(home: Path):
    from rplat.station.discovery import SimWiring
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    p = Platform.ephemeral(home)
    return p, acc.build_report(
        p,
        station="sim6",
        workspace_id=LOCAL_WORKSPACE_ID,
        wiring=SimWiring(station="sim6"),
        suite=SUITE,
        allow_fakes=True,
    )


# ---------------------------------------------------------------- refused before anything runs


def test_a_station_that_is_not_enrolled_is_refused_and_nothing_is_written(tmp_path):
    home = tmp_path / "home"
    r = cli("accept", "--station", "sim6", "--min-success", "0.5", "--cases", "2", home=home)
    assert r.exit_code == 2 and "not enrolled" in r.output, r.output
    assert not (home / "reports").exists()
    assert [e for e in Platform.ephemeral(home).meta.find(Event) if e.type == acc.EVENT] == []


def test_the_bar_is_never_a_default(home):
    r = cli("accept", "--station", "sim6", "--cases", "2", home=home)
    assert r.exit_code == 2 and "the bar" in r.output and "not stated" in r.output, r.output
    assert Platform.ephemeral(home).meta.find(TrialPlan) == [] and not (home / "reports").exists()


def test_fakes_not_allowed_refuses_before_anything_runs(home):
    r = cli("accept", "--station", "sim6", "--min-success", "0.5", home=home, fakes=False)
    assert r.exit_code == 2 and "fake" in r.output.lower(), r.output
    assert Platform.ephemeral(home).meta.find(TrialPlan) == []


@pytest.mark.parametrize(
    "args,match",
    [
        (["--config", "sim7"], "is for station 'sim7'"),
        (["--policy", "grpc"], "no bundled policy config"),
        (["--cases", "0"], "cases must be"),
        (["--episode-s", "nan"], "episode_s"),
    ],
)
def test_a_request_that_does_not_check_is_refused(home, args, match):
    r = cli("accept", "--station", "sim6", "--min-success", "0.5", *args, home=home)
    assert r.exit_code == 2 and match in r.output, r.output
    assert Platform.ephemeral(home).meta.find(TrialPlan) == []


# ---------------------------------------------------------------- not accepted, by name


def test_a_checkpoint_no_comparison_confirmed_is_not_accepted_and_every_number_still_traces(home):
    p, rep = report_of(home)
    by = {c.name: c for c in rep.checks}
    assert [c.name for c in rep.checks] == list(acc.CHECKS)
    assert not by["confirmed"].ok and "starting point" in by["confirmed"].detail
    assert all(by[n].ok for n in ("station", "promoted", "no_regression", "verifies_here", "lineage")), rep.checks
    assert "of 2 judged (2 cases)" in by["regression_suite"].detail  # it ran: every case judged
    assert not rep.accepted and rep.verdict == "not accepted" and rep.reasons[0].startswith("confirmed:")
    assert rep.comparison_id is None and not [n for n in rep.numbers if n.source_id.startswith("cmp_")]
    rep = acc.write_report(p, rep)
    ev, body = acc.read_report(p, rep.report_id)
    assert ev.data["verdict"] == "not accepted" and b"NOT ACCEPTED" in body and b"starting point" in body
    from rplat.store.lineage import lineage
    from rplat.store.scope import scoped

    for n in rep.numbers:
        nodes = lineage(scoped(p.meta, rep.workspace_id), n.source_id)
        assert all(x.found for x in nodes) and acc.NEEDS[n.source_id.split("_")[0]] <= {x.kind for x in nodes}


def test_the_cli_says_not_accepted_with_exit_1_and_writes_the_report(home):
    r = cli(
        "accept", "--station", "sim6", "--min-success", "0.01", "--cases", "2", "--episode-s", "6", "--json", home=home
    )
    assert r.exit_code == 1, r.output
    d = json.loads(r.stdout)
    assert d["verdict"] == "not accepted" and d["written"] and Path(d["files"]["md"]["path"]).is_file()


def test_a_report_missing_a_check_is_never_accepted():
    rep = acc.AcceptanceReport(station="s", workspace_id=new_id("ws"))
    rep.checks = [acc.Check(n, True, "ok") for n in acc.CHECKS[:-1]]
    assert not rep.accepted and rep.reasons == ["lineage: not checked (an earlier check failed)"]
    rep.checks = [acc.Check(n, True, "ok") for n in reversed(acc.CHECKS)]
    assert not rep.accepted  # every check, but not in order


def test_numbers_that_do_not_trace_are_left_out_by_name(home):
    from rplat.schema import Checkpoint

    p = Platform.ephemeral(home)
    ck = p.meta.find(Checkpoint)[0]
    ws = ck.workspace_id
    nums = [
        Number("ok", 1.0, ck.id),
        Number("gone", 1.0, new_id("ck")),
        Number("nan", float("nan"), ck.id),
        Number("bool", True, ck.id),
        Number("kind", 1.0, ck.dataset_revision_id.replace("ds_", "ses_")),
        Number("elsewhere", 1.0, ck.id),
    ]
    kept, reached, lost = acc.trace(p.meta, ws, nums[:-1])
    assert [n.name for n in kept] == ["ok"] and set(reached) == {ck.id}
    text = "; ".join(lost)
    for name in ("gone", "nan", "bool", "kind"):
        assert f"{name}" in text, text
    kept, _, lost = acc.trace(p.meta, new_id("ws"), nums[-1:])  # another workspace cannot see it
    assert kept == [] and "not stored in workspace" in lost[0]


def test_a_chain_that_names_a_record_no_longer_stored_drops_the_number(home):
    from rplat.schema import Checkpoint, DatasetRevision

    p = Platform.ephemeral(home)
    ck = p.meta.find(Checkpoint)[0]
    rev = p.meta.get(DatasetRevision, ck.dataset_revision_id)
    missing = new_id("ep")
    broken = p.meta.put(
        DatasetRevision(workspace_id=rev.workspace_id, name="broken", task_id=rev.task_id, episode_ids=[missing])
    )
    _, _, lost = acc.trace(p.meta, rev.workspace_id, [Number("revision.episodes", 1, broken.id)])
    assert lost and "not stored" in lost[0] and missing in lost[0]


# ---------------------------------------------------------------- writing the document


def _small(home: Path):
    from rplat.schema import Station

    p = Platform.ephemeral(home)
    st = p.meta.find(Station)[0]
    rep = acc.AcceptanceReport(station="sim6", workspace_id=st.workspace_id, station_id=st.id)
    rep.checks = [acc.Check("station", True, "ok")]
    return p, rep


@pytest.mark.parametrize("fail_on", [1, 2])
def test_a_document_that_cannot_be_put_in_place_is_never_visible_and_is_recorded_unwritten(home, monkeypatch, fail_on):
    p, rep = _small(home)
    real, calls = os.replace, []

    def replace(a, b):
        calls.append(b)
        if len(calls) == fail_on:
            raise OSError(28, "No space left on device")
        return real(a, b)

    monkeypatch.setattr(acc.os, "replace", replace)
    with pytest.raises(acc.ReportNotWritten, match="No space left"):
        acc.write_report(p, rep)
    folder = acc.report_dir(p.home, rep.station_id)
    assert list(folder.iterdir()) == []  # neither file, no temp file
    ev = p.meta.get(Event, rep.report_id)
    assert ev.data["written"] is False and "No space left" in ev.data["write_error"]
    with pytest.raises(ValueError, match="was not written"):
        acc.read_report(p, rep.report_id)


@pytest.mark.parametrize("at", ["write", "rename"])
def test_the_command_says_when_the_document_was_not_written(home, monkeypatch, at):
    real_replace, real_open = os.replace, open

    def replace(a, b):
        if at == "rename" and "acceptance" in str(b):
            raise OSError(28, "No space left on device")
        return real_replace(a, b)

    def open_(f, *a, **k):
        if at == "write" and "acceptance" in str(f):
            raise OSError(28, "No space left on device")
        return real_open(f, *a, **k)

    monkeypatch.setattr(acc.os, "replace", replace)
    monkeypatch.setattr(acc, "open", open_, raising=False)
    r = cli("accept", "--station", "sim6", "--min-success", "0.01", "--cases", "1", "--episode-s", "6", home=home)
    assert r.exit_code == 4 and "was not written" in r.output and "No space left" in r.output, r.output
    assert "Traceback" not in r.output
    assert [f for f in (home / "reports").rglob("*") if f.is_file()] == []
    (ev,) = [e for e in Platform.ephemeral(home).meta.find(Event) if e.type == acc.EVENT]
    assert ev.data["written"] is False and "No space left" in ev.data["write_error"]


def test_an_interrupt_while_the_document_is_put_in_place_leaves_no_file(home, monkeypatch):
    p, rep = _small(home)
    real, calls = os.replace, []

    def replace(a, b):
        calls.append(b)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(a, b)

    monkeypatch.setattr(acc.os, "replace", replace)
    with pytest.raises(KeyboardInterrupt):
        acc.write_report(p, rep)
    assert list(acc.report_dir(p.home, rep.station_id).iterdir()) == []
    assert p.meta.get(Event, rep.report_id).data["written"] is False


def test_a_document_changed_after_it_was_written_is_refused_on_read(home):
    p, rep = _small(home)
    acc.write_report(p, rep)
    md = Path(rep.files["md"]["path"])
    md.write_text(md.read_text().replace("NOT ACCEPTED", "ACCEPTED"))
    with pytest.raises(ValueError, match="not the ones recorded"):
        acc.read_report(p, rep.report_id)
    md.unlink()
    with pytest.raises(ValueError, match="cannot be read"):
        acc.read_report(p, rep.report_id)


def test_no_station_no_report(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    with pytest.raises(acc.AcceptanceRefused):
        acc.write_report(p, acc.AcceptanceReport(station="sim6", workspace_id=new_id("ws")))
    assert not (tmp_path / "home" / "reports").exists() and p.meta.find(Event) == []


# ---------------------------------------------------------------- the twin section


def test_a_twin_whose_record_or_saved_fit_does_not_check_shows_no_number(home):
    from rplat.schema import Station, Twin

    assert cli("twin", "build", "sim6", home=home, fakes=False).exit_code == 0
    p = Platform.ephemeral(home)
    st = p.meta.find(Station, name="sim6")[0]
    (tw,) = p.meta.find(Twin, station_id=st.id)
    sec, nums = acc.twin_section(p, st, st.workspace_id)
    assert sec["level"] == "L1" and nums == [] and "no calibration is saved" in sec["notes"][0]
    folder = home / "work" / "twins" / st.workspace_id / "sim6"
    (folder / "sysid.json").write_text('{"run_id": "sysid-forged"}')
    sec, nums = acc.twin_section(p, st, st.workspace_id)
    assert nums == [] and "does not read" in sec["notes"][0]
    p.meta.update(Twin, tw.id, fidelity_level="L2")  # the record claims more than the scene and gates give
    sec, nums = acc.twin_section(p, st, st.workspace_id)
    assert nums == [] and "the twin record says L2" in sec["notes"][0]
    (folder / "scene.yaml").write_text("not: [a scene")
    sec, nums = acc.twin_section(p, st, st.workspace_id)
    assert nums == [] and "cannot be read" in sec["notes"][0]


# ---------------------------------------------------------------- found by the self-check (each failed before its fix)


def _signed_off_world():
    """A fake-store station whose default was promoted on a confirming comparison over a clean baseline."""
    from types import SimpleNamespace

    from rplat.adapters.meta.fake import FakeMetaStore
    from rplat.improve.promote import promotion_id
    from rplat.schema import Checkpoint, Comparison, DeviceBinding, Promotion, Station, StationSnapshot
    from rplat.schema.examples import example_execution_settings

    meta, ws, es, task = FakeMetaStore(), new_id("ws"), example_execution_settings(), new_id("task")
    base = meta.put(Checkpoint(workspace_id=ws, task_id=task, policy_adapter="bc_mlp", execution=es))
    ck = meta.put(Checkpoint(workspace_id=ws, task_id=task, policy_adapter="bc_mlp", execution=es, parent_id=base.id))
    st = meta.put(Station(workspace_id=ws, name="sim6"))
    snap = meta.put(
        StationSnapshot(
            workspace_id=ws,
            station_id=st.id,
            version=1,
            devices=[DeviceBinding(role="cam", kind="camera", adapter="sim", serial="1")],
        )
    )
    meta.update(Station, st.id, current_snapshot_id=snap.id, live_checkpoint_id=ck.id)
    cmp = meta.put(
        Comparison(
            workspace_id=ws,
            plan_id=new_id("tp"),
            baseline_id=base.id,
            candidate_id=ck.id,
            n_baseline=20,
            n_candidate=20,
            p_baseline=0.4,
            p_candidate=0.8,
            ci_diff=(0.2, 0.6),
            ci_level=0.95,
            p_value=0.01,
            decision="candidate_better",
            exploratory=False,
        )
    )
    meta.put(
        Promotion(
            id=promotion_id(ws, st.id, 0),
            workspace_id=ws,
            station_id=st.id,
            checkpoint_id=base.id,
            approved_by=new_id("mem"),
            action="promote",
        )
    )
    meta.put(
        Promotion(
            id=promotion_id(ws, st.id, 1),
            workspace_id=ws,
            station_id=st.id,
            checkpoint_id=ck.id,
            previous_checkpoint_id=base.id,
            comparison_id=cmp.id,
            approved_by=new_id("mem"),
            action="promote",
        )
    )
    return SimpleNamespace(meta=meta, ws=ws, st=meta.get(Station, st.id), ck=ck, base=base, snap=snap)


def _sign_off(w, monkeypatch, during):
    from types import SimpleNamespace

    from rplat.eval import regression as rg

    monkeypatch.setattr("rplat.improve.round.rests_on_every_pair", lambda meta, c, index: None)
    monkeypatch.setattr("rplat.improve.round._index", lambda platform: None)  # a fake store: no index to open
    monkeypatch.setattr("rplat.improve.promote.verify_for_station", lambda *a, **k: None)
    monkeypatch.setattr(acc, "twin_section", lambda *a, **k: (None, []))
    monkeypatch.setattr(acc, "trace", lambda meta, ws, nums: (list(nums), {n.source_id: [] for n in nums}, []))
    suite = RegressionSuite(cases=1, min_success=0.05)
    result = rg.RegressionResult(
        new_id("ev"),
        new_id("tp"),
        w.ck.id,
        w.st.id,
        w.snap.id,
        suite,
        rg.Verdict(1, 1, 1, 1.0, 0.8, 1.0, 0.95, "pass", ()),
        [],
    )

    def run_suite(platform, suite, *, station, checkpoint_id, **kw):
        during(platform, station, checkpoint_id)
        return result

    monkeypatch.setattr("rplat.eval.regression.run_suite", run_suite)
    monkeypatch.setattr("rplat.eval.regression.check_recorded", lambda *a: result)
    return acc.build_report(
        SimpleNamespace(meta=w.meta, home=Path("/nonexistent")),
        station="sim6",
        workspace_id=w.ws,
        wiring=SimpleNamespace(role="follower"),
        suite=suite,
        allow_fakes=True,
    )


def _regressed(w, platform, station, checkpoint_id):
    from rplat.improve.promote import append_check, promotion_id

    append_check(
        platform.meta,
        workspace_id=w.ws,
        station_id=station.id,
        data={
            "regressed": True,
            "checkpoint_id": checkpoint_id,
            "promotion_id": promotion_id(w.ws, station.id, 1),
            "baseline_id": w.base.id,
            "reasons": ["recorded while the suite ran"],
        },
    )


def test_the_signed_off_world_is_accepted_when_nothing_happens(monkeypatch):
    w = _signed_off_world()
    rep = _sign_off(w, monkeypatch, lambda *a: None)
    assert rep.accepted, [c.to_dict() for c in rep.checks]


def test_a_regression_recorded_while_the_suite_runs_is_not_signed_off(monkeypatch):
    w = _signed_off_world()
    rep = _sign_off(w, monkeypatch, lambda *a: _regressed(w, *a))
    by = {c.name: c for c in rep.checks}
    assert not rep.accepted and not by["no_regression"].ok and "while the suite ran" in by["no_regression"].detail
    assert [c.name for c in rep.checks] == list(acc.CHECKS)


def test_a_default_that_changes_while_the_suite_runs_is_not_signed_off(monkeypatch):
    from rplat.improve.promote import promotion_id
    from rplat.schema import Promotion

    w = _signed_off_world()

    def rolled_back(platform, station, checkpoint_id):
        platform.meta.put(
            Promotion(
                id=promotion_id(w.ws, station.id, 2),
                workspace_id=w.ws,
                station_id=station.id,
                checkpoint_id=w.base.id,
                previous_checkpoint_id=w.ck.id,
                approved_by=new_id("mem"),
                action="rollback",
            )
        )

    rep = _sign_off(w, monkeypatch, rolled_back)
    by = {c.name: c for c in rep.checks}
    assert not rep.accepted and not by["promoted"].ok and "while the suite ran" in by["promoted"].detail


def test_an_unreadable_calibration_is_a_note_not_a_crash(home, monkeypatch):
    from rplat.schema import Station

    assert cli("twin", "build", "sim6", home=home, fakes=False).exit_code == 0
    p = Platform.ephemeral(home)
    st = p.meta.find(Station, name="sim6")[0]
    (home / "work" / "twins" / st.workspace_id / "sim6" / "sysid.json").write_bytes(b"{}")
    real = Path.read_bytes

    def read_bytes(self):
        if self.name == "sysid.json":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    sec, nums = acc.twin_section(p, st, st.workspace_id)
    assert nums == [] and "cannot be read" in sec["notes"][-1] and "PermissionError" in sec["notes"][-1], sec


@pytest.mark.parametrize("name", ["../../twins/ws_x/victim", "a/b", "..", ".", "", "sim6\x00"])
def test_a_station_name_that_is_not_a_plain_name_is_never_used_as_a_path(home, monkeypatch, name):
    from types import SimpleNamespace

    from rplat.schema import Station, Twin

    p = Platform.ephemeral(home)
    st = p.meta.find(Station, name="sim6")[0]
    p.meta.put(Twin(workspace_id=st.workspace_id, station_id=st.id, fidelity_level="L1", scene_digest="d"))
    monkeypatch.setattr("rplat.twin.scene.Scene.load", lambda path: pytest.fail(f"read {path}"))
    sec, nums = acc.twin_section(p, SimpleNamespace(id=st.id, name=name), st.workspace_id)
    assert nums == [] and "not a plain name" in sec["notes"][0], sec


def test_an_interrupt_after_the_report_is_recorded_says_so(home, monkeypatch):
    real, calls = os.replace, []

    def replace(a, b):
        calls.append(b) if "acceptance" in str(b) else None
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(a, b)

    monkeypatch.setattr(acc.os, "replace", replace)
    r = cli("accept", "--station", "sim6", "--min-success", "0.01", "--cases", "1", "--episode-s", "6", home=home)
    ev = [e for e in Platform.ephemeral(home).meta.find(Event) if e.type == acc.EVENT]
    assert r.exit_code == 130 and len(ev) == 1 and ev[0].data["written"] is False
    assert f"{ev[0].id} is recorded as not written" in r.output and "no report was recorded" not in r.output, r.output


# ---------------------------------------------------------------- found in review round 1 (each failed on 921177d)


class _Killed(BaseException):
    """Stands in for a kill: nothing after it is allowed to reach the store."""


def _kill_after_the_event_is_stored(p, monkeypatch):
    real_put = p.meta.put

    def put(rec):
        out = real_put(rec)
        if isinstance(rec, Event) and rec.type == acc.EVENT:
            monkeypatch.setattr(p.meta, "put", lambda *a, **k: pytest.fail("a write after the kill"))
            monkeypatch.setattr(p.meta, "update", lambda *a, **k: pytest.fail("a write after the kill"))
            raise _Killed
        return out

    monkeypatch.setattr(p.meta, "put", put)


def test_a_kill_right_after_the_event_is_stored_leaves_it_saying_not_written(home, monkeypatch):
    p, rep = _small(home)
    _kill_after_the_event_is_stored(p, monkeypatch)
    with pytest.raises(_Killed):
        acc.write_report(p, rep)
    ev = Platform.ephemeral(home).meta.get(Event, rep.report_id)
    assert ev.data["written"] is False, ev.data
    assert [f for f in (home / "reports").rglob("*") if f.is_file()] == []  # no document, no temp file
    with pytest.raises(ValueError, match="was not written"):
        acc.read_report(Platform.ephemeral(home), rep.report_id)


def test_a_disk_full_store_after_a_failed_rename_still_says_not_written(home, monkeypatch):
    p, rep = _small(home)

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(acc.os, "replace", full)
    monkeypatch.setattr(p.meta, "update", full)
    with pytest.raises(acc.ReportNotWritten) as e:
        acc.write_report(p, rep)
    assert e.value.report.written is False
    assert Platform.ephemeral(home).meta.get(Event, rep.report_id).data["written"] is False
    assert list(acc.report_dir(home, rep.station_id).iterdir()) == []


def test_marking_written_that_fails_with_a_failed_note_leaves_the_documents_to_a_record_saying_not_written(
    home, monkeypatch
):
    p, rep = _small(home)

    def full(*a, **k):
        raise OSError(28, "database or disk is full")

    monkeypatch.setattr(p.meta, "update", full)
    with pytest.raises(acc.ReportNotWritten, match="noting it on the record failed") as e:
        acc.write_report(p, rep)
    assert "disk is full" in str(e.value) and e.value.report.written is False
    fresh = Platform.ephemeral(home)
    assert fresh.meta.get(Event, rep.report_id).data["written"] is False
    with pytest.raises(ValueError, match="was not written"):
        acc.read_report(fresh, rep.report_id)
    assert not [f for f in acc.report_dir(home, rep.station_id).iterdir() if f.name.startswith(".")]  # no temps


def test_a_written_report_reads_back_as_written(home):
    p, rep = _small(home)
    acc.write_report(p, rep)
    ev, body = acc.read_report(Platform.ephemeral(home), rep.report_id)
    assert ev.data["written"] is True and "write_error" not in ev.data and body.startswith(b"# Acceptance report")


def test_an_interrupt_after_the_suite_verdict_is_recorded_says_the_verdict_is_recorded(home, monkeypatch):
    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(acc, "trace", boom)
    r = cli("accept", "--station", "sim6", "--min-success", "0.01", "--cases", "1", "--episode-s", "6", home=home)
    (ev,) = [e for e in Platform.ephemeral(home).meta.find(Event) if e.type == "regression_suite"]
    assert r.exit_code == 130 and f"the regression suite's verdict is recorded as {ev.id}" in r.output, r.output
    assert "no verdict" not in r.output


@pytest.mark.parametrize("ws", ["../../x", "ws_short", "sta_000000000000000a", ""])
def test_a_workspace_that_is_not_a_workspace_id_is_refused(home, ws):
    r = cli("accept", "--station", "sim6", "--min-success", "0.5", "--workspace", ws, home=home)
    assert r.exit_code == 2 and "not a workspace id" in r.output and "Traceback" not in r.output, r.output
    assert Platform.ephemeral(home).meta.find(TrialPlan) == []
    with pytest.raises(acc.AcceptanceRefused, match="not a workspace id"):
        acc.build_report(
            Platform.ephemeral(home), station="sim6", workspace_id=ws, wiring=None, suite=SUITE, allow_fakes=True
        )


# ---------------------------------------------------------------- found in review round 2 (failed on 061ff18)


def test_an_interrupt_just_after_the_written_mark_commits_never_undoes_the_documents(home, monkeypatch):
    """The mark is in the store, then an interrupt lands before ``update`` returns, then a kill hits the first file
    the cleanup touches. The record and the documents must still agree."""
    p, rep = _small(home)
    real_update, real_unlink = p.meta.update, Path.unlink

    def update(kind, rid, **kw):
        out = real_update(kind, rid, **kw)
        if (kw.get("data") or {}).get("written") is True:
            raise KeyboardInterrupt
        return out

    def unlink(self, *a, **k):
        if self.suffix in (".md", ".json") and not self.name.startswith("."):
            real_unlink(self, *a, **k)
            raise _Killed
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(p.meta, "update", update)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises((KeyboardInterrupt, _Killed)):
        acc.write_report(p, rep)
    monkeypatch.undo()
    fresh = Platform.ephemeral(home)
    ev = fresh.meta.get(Event, rep.report_id)
    there = {k: Path(v["path"]).exists() for k, v in ev.data["files"].items()}
    assert ev.data["written"] is True and there == {"md": True, "json": True}, (ev.data["written"], there)
    acc.read_report(fresh, rep.report_id)  # it reads back whole


def test_a_store_error_while_marking_written_still_takes_the_documents_away_when_the_mark_did_not_land(
    home, monkeypatch
):
    p, rep = _small(home)
    real_update = p.meta.update

    def update(kind, rid, **kw):
        if (kw.get("data") or {}).get("written") is True:
            raise OSError(28, "database or disk is full")
        return real_update(kind, rid, **kw)

    monkeypatch.setattr(p.meta, "update", update)
    with pytest.raises(acc.ReportNotWritten, match="disk is full"):
        acc.write_report(p, rep)
    ev = Platform.ephemeral(home).meta.get(Event, rep.report_id)
    assert ev.data["written"] is False and "disk is full" in ev.data["write_error"]
    assert list(acc.report_dir(home, rep.station_id).iterdir()) == []


def test_a_failure_before_the_mark_notes_the_record_before_any_document_goes(home, monkeypatch):
    """Round 2 (live lane): the record is reset before the documents are unlinked, so a kill between them leaves a
    record that says not written."""
    p, rep = _small(home)
    real_update, order = p.meta.update, []

    def update(kind, rid, **kw):
        d = kw.get("data") or {}
        if d.get("written") is True:
            raise OSError(28, "database or disk is full")
        order.append("record")
        return real_update(kind, rid, **kw)

    real_unlink = Path.unlink

    def unlink(self, *a, **k):
        if self.suffix in (".md", ".json") and not self.name.startswith("."):
            order.append("document")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(p.meta, "update", update)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(acc.ReportNotWritten):
        acc.write_report(p, rep)
    assert order and order[0] == "record" and order.count("document") == 2, order


def test_an_interrupt_while_the_written_report_is_shown_says_it_is_recorded(home, monkeypatch):
    from rplat.cli import accept as cli_accept

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_accept, "emit", boom)
    r = cli("accept", "--station", "sim6", "--min-success", "0.01", "--cases", "1", "--episode-s", "6", home=home)
    (ev,) = [e for e in Platform.ephemeral(home).meta.find(Event) if e.type == acc.EVENT]
    assert r.exit_code == 130 and f"report {ev.id} is recorded and written" in r.output, r.output
    assert ev.data["written"] is True
