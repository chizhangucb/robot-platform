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
    start_station(p, member_id=member, workspace_id=LOCAL_WORKSPACE_ID, recipe=starter_recipe(), episodes=2,
                  episode_s=6.0, allow_fakes=True, wiring=SimWiring(station="sim6"))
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
    return p, acc.build_report(p, station="sim6", workspace_id=LOCAL_WORKSPACE_ID, wiring=SimWiring(station="sim6"),
                               suite=SUITE, allow_fakes=True)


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


@pytest.mark.parametrize("args,match", [(["--config", "sim7"], "is for station 'sim7'"),
                                        (["--policy", "grpc"], "no bundled policy config"),
                                        (["--cases", "0"], "cases must be"),
                                        (["--episode-s", "nan"], "episode_s")])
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
    r = cli("accept", "--station", "sim6", "--min-success", "0.01", "--cases", "2", "--episode-s", "6", "--json",
            home=home)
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
    nums = [Number("ok", 1.0, ck.id), Number("gone", 1.0, new_id("ck")), Number("nan", float("nan"), ck.id),
            Number("bool", True, ck.id), Number("kind", 1.0, ck.dataset_revision_id.replace("ds_", "ses_")),
            Number("elsewhere", 1.0, ck.id)]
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
    broken = p.meta.put(DatasetRevision(workspace_id=rev.workspace_id, name="broken", task_id=rev.task_id,
                                        episode_ids=[missing]))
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


def test_the_command_says_when_the_document_was_not_written(home, monkeypatch):
    def replace(a, b):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(acc.os, "replace", replace)
    r = cli("accept", "--station", "sim6", "--min-success", "0.01", "--cases", "1", "--episode-s", "6", home=home)
    assert r.exit_code == 4 and "was not written" in r.output, r.output
    assert [f for f in (home / "reports").rglob("*") if f.is_file()] == []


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
    (folder / "sysid.json").write_text("{\"run_id\": \"sysid-forged\"}")
    sec, nums = acc.twin_section(p, st, st.workspace_id)
    assert nums == [] and "does not read" in sec["notes"][0]
    p.meta.update(Twin, tw.id, fidelity_level="L2")  # the record claims more than the scene and gates give
    sec, nums = acc.twin_section(p, st, st.workspace_id)
    assert nums == [] and "the twin record says L2" in sec["notes"][0]
    (folder / "scene.yaml").write_text("not: [a scene")
    sec, nums = acc.twin_section(p, st, st.workspace_id)
    assert nums == [] and "cannot be read" in sec["notes"][0]
