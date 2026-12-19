"""The v1 stage test (spec CHI-978, plan B15), on simulated stations only (Chi, 2026-12-16: the real-arm parts of v1
stay with B13 and the bench runbooks). Each test is one part of v1, run end to end through the platform's own paths:

- the same task moves to ``sim7`` (a 7 joint arm) with the policy behind a server, by config only: ``rplat demo
  --station sim7 --policy http`` runs a round to a confirmed, promoted gain, and ``rplat accept`` signs the station
  off, every number in its report opening its lineage;
- a seeded stuck episode is caught by the stuck monitor, queued, claimed and rescued through the takeover machine,
  and its takeover frames train a checkpoint (pause, sync and blend frames do not);
- an L2 twin is calibrated against a "real" sim with hidden parameters and reports its residual, in ``rplat twin``
  and in the acceptance report's twin section;
- the network to the shared server is cut mid-session: the station keeps running, buffers, then syncs, and the
  server ends with the same records and file hashes.

The rescue runs in sim time with the sim person (``ScriptedRescuer``), who claims through the same queue the console
writes to; the console's real-time route is B06's test (``tests/web/test_rescue_live.py``), which runs alone in CI.

Wall time budget (plan: 15 min). CI runs the tests in parallel shards, so the budget is checked by running the whole
file once, serially, in a child pytest:

    RPLAT_B15_LIVE=1 uv run pytest tests/e2e/test_v1.py -k budget -s
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "store"))  # sync_kit: a server and a network to cut

LOCAL = (pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"]))  # the fake policy server, on localhost
FOUR = {"station_snapshot", "dataset_revision", "checkpoint", "trial_plan"}
BUDGET_S = 15 * 60
DEMO = ["--start-episodes", "5", "--episodes", "30", "--pairs", "30"]  # the demo's own defaults, said out loud
CASES = "10"
#: the acceptance bar on the regression suite's 95% lower bound. The bar is the station owner's (``rplat accept``
#: has no default); this one asks only that the sim policy is clearly not hopeless: 2 of 10 clears it.
BAR = "0.05"


def local(fn):
    for m in LOCAL:
        fn = m(fn)
    return fn


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from rplat.safety import reset_stations

    for k in ("RPLAT_LOGIN", "RPLAT_TOKEN", "RPLAT_ALLOW_FAKES"):
        monkeypatch.delenv(k, raising=False)
    reset_stations()
    yield
    reset_stations()


def cli(*args: str, home: Path, fakes: bool = True):
    from rplat.cli import build_app

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RPLAT_HOME", str(home))
        if fakes:
            mp.setenv("RPLAT_ALLOW_FAKES", "1")
        return CliRunner().invoke(build_app(), list(args))


def demo_sim7(root: Path):
    """``rplat demo --station sim7 --policy http`` in a fresh home: its JSON and the home. One test runs it, so CI's
    parallel workers never run it twice."""
    home = root / "sim7"
    r = cli(
        "demo",
        "--home",
        str(home),
        "--station",
        "sim7",
        "--policy",
        "http",
        *DEMO,
        "--json",
        home=root / "config-home",
        fakes=False,
    )
    assert r.exit_code == 0, r.output
    assert not (root / "config-home").exists()  # the demo must not need or touch the configured home
    return json.loads(r.stdout), home


def _platform(home: Path):
    from rplat.platform import Platform

    return Platform.ephemeral(home)


def _chain(meta, ws, source_id):
    """The kinds a record's lineage reaches, every record in it stored."""
    from rplat.store.lineage import lineage
    from rplat.store.scope import scoped

    nodes = lineage(scoped(meta, ws), source_id)
    missing = [(x.kind, x.id, x.via) for x in nodes if not x.found]
    assert not missing, f"{source_id}: lineage names records that are not stored: {missing}"
    return {x.kind for x in nodes}


# ---------------------------------------------------------------- the same task on sim7, the policy behind a server


@local
def test_the_same_task_runs_on_sim7_with_a_second_policy_by_config_only_and_rplat_accept_signs_it_off(tmp_path):
    data, home = demo_sim7(tmp_path)
    check_the_round(data, home)
    check_the_acceptance(data, home)


def check_the_round(data, home):
    from rplat.schema import Round, Task
    from rplat.station.loop import TASK_KEY

    rnd = data["round"]
    assert (data["station"], data["robot"], rnd["station"]) == ("sim7", "sim7", "sim7")
    assert data["config"]["station"]["file"].endswith("stations/sim7.yaml")  # bundled config files, nothing else
    assert data["config"]["policy"]["file"].endswith("policies/http.yaml")
    runs = data["policy_runs"]
    assert runs and all(x["adapter"] == "http" and x["served_by"] == "fake_remote" for x in runs), runs
    assert rnd["status"] == "promoted" and rnd["decision"] == "candidate_better" and not rnd["exploratory"], rnd
    nums = {n["name"]: n["value"] for n in rnd["numbers"]}
    assert nums["compare.ci_low"] > 0 and nums["compare.difference"] > 0
    meta = _platform(home).meta
    task = meta.get(Task, meta.get(Round, rnd["round_id"]).task_id)
    assert task.key == TASK_KEY  # the same task as sim6's v0 loop
    for n in data["start"]["numbers"] + rnd["numbers"]:
        _chain(meta, rnd["workspace_id"], n["source_id"])


def check_the_acceptance(data, home):
    """``rplat accept`` on the demo's home: every check passes and every number in the report opens its lineage."""
    from rplat.eval.acceptance import CHECKS, NEEDS, read_report
    from rplat.eval.regression import check_recorded
    from rplat.schema import Checkpoint, Comparison, DatasetRevision, Event

    r = cli(
        "accept", "--station", "sim7", "--policy", "http", "--cases", CASES, "--min-success", BAR, "--json", home=home
    )
    assert r.exit_code == 0, r.output
    rep = json.loads(r.stdout)
    assert rep["verdict"] == "accepted" and rep["reasons"] == [], rep["reasons"]
    assert [c["name"] for c in rep["checks"]] == list(CHECKS) and all(c["ok"] for c in rep["checks"])
    assert rep["checkpoint_id"] == data["round"]["checkpoint_id"]
    assert rep["comparison_id"] == data["round"]["comparison_id"]
    assert rep["promotion_id"] == data["round"]["promotion_id"]
    p = _platform(home)
    ws = rep["workspace_id"]
    names = {n["name"] for n in rep["numbers"]}
    assert {
        "compare.ci_low",
        "train.loss",
        "revision.episodes",
        "regression.success_rate",
        "regression.ci_low",
    } <= names, names
    for n in rep["numbers"]:  # every number opens its lineage, walked here again, and is its record's own
        src = n["source_id"]
        assert NEEDS[src.split("_", 1)[0]] <= _chain(p.meta, ws, src), n
        field = n["name"].split(".", 1)[1]
        if src.startswith("cmp_"):
            c = p.meta.get(Comparison, src)
            want = {
                "pairs": c.n_candidate,
                "difference": c.p_candidate - c.p_baseline,
                "ci_low": c.ci_diff[0],
                "ci_high": c.ci_diff[1],
            }.get(field, getattr(c, field, None))
        elif src.startswith("ev_"):
            ev = p.meta.get(Event, src)
            want = {"cases": ev.data["planned"], "success_rate": ev.data["rate"]}.get(field, ev.data.get(field))
        elif src.startswith("ds_"):
            want = len(p.meta.get(DatasetRevision, src).episode_ids)
        else:
            ck = p.meta.get(Checkpoint, src)
            assert n["value"] in [pytest.approx(v) for v in ck.metrics.values()], n
            continue
        assert n["value"] == pytest.approx(want), n
    reg = check_recorded(p.meta, rep["regression_event_id"], ws)  # its verdict reads back from its stored trials
    assert reg.verdict.verdict == "pass" and reg.verdict.judged == int(CASES)
    ev, body = read_report(p, rep["report_id"])  # the document is the one recorded, byte for byte
    assert ev.data["verdict"] == "accepted" and b"**ACCEPTED**" in body
    assert all(n["source_id"].encode() in body for n in rep["numbers"])
    shown = cli("lineage", rep["comparison_id"], "--json", home=home)  # the command a person runs opens the chain
    assert shown.exit_code == 0 and FOUR <= {x["kind"] for x in json.loads(shown.stdout)["nodes"]}


# ---------------------------------------------------------------- a stuck episode is rescued and its takeover trains


def test_a_seeded_stuck_episode_is_rescued_and_its_takeover_frames_train(tmp_path):
    from rplat.adapters.robot.sim6 import SCRIPTED_WAYPOINTS
    from rplat.api.local_owner import ensure_local_owner
    from rplat.data.index import Index
    from rplat.data.loader import training_view
    from rplat.data.revision import Datasets
    from rplat.improve import round as rnd
    from rplat.rescue.escalation import Ladder, ScriptedRescuer, run_rescue_session, sim_availability
    from rplat.rescue.queue import RescueQueue
    from rplat.schema import Checkpoint, DatasetRevision, Episode
    from rplat.schema.vocab import NON_TRAINING_PHASES
    from rplat.rescue.takeover import TakeoverSettings
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimWiring

    ws = snap.LOCAL_WORKSPACE_ID
    p = _platform(tmp_path / "home")
    q = RescueQueue(p.meta, ws)
    r = run_rescue_session(
        p,
        SimWiring(station="sim6", control_hz=50.0),
        workspace_id=ws,
        queue=q,
        ladder=Ladder(sim_availability(in_episode=False)),
        rescuer=ScriptedRescuer(claim_after_s=0.5, correct_s=1.0),
        settings=TakeoverSettings(leader_drive=True),
        stuck_after_s=2.0,
        episodes=2,
        episode_s=9.0,
        leader_waypoints=[(*SCRIPTED_WAYPOINTS[0][:5], 0.02)],
        sim_time=True,
        threaded=False,
        allow_fakes=True,
    )
    # caught by the stuck monitor, queued, claimed, rescued by takeover, resolved; nothing left waiting
    assert r.session.stopped is None and r.problems == [] and r.waiting is None, (r.session.stopped, r.problems)
    assert [a["monitor"] for a in r.alerts] == ["stuck"]
    assert [e["type"] for e in r.desk] == [
        "monitor_alert",
        "escalation",
        "rescue_queued",
        "rescue_claimed",
        "rescue_resolved",
    ]
    (rescued,) = r.rescued
    assert q.open() == [] and q.history()[0]["monitor"] == "stuck"
    assert "rescued" in Index(p.home / "index").episode(rescued).labels

    # its session goes through the round's own gate, revision and training
    passed, refused = rnd.gate_step(p, r.session.session_id)
    assert rescued in passed and refused == {}
    revised = rnd.revise_step(p, name="rescued", sessions=[r.session.session_id], workspace_id=ws)
    with Index(p.home / "index").locked():
        member = ensure_local_owner(p.meta)
    ck, _bench, _job = rnd.train_step(
        p, recipe=rnd.default_recipe(), revision_id=revised.revision.id, member_id=member, workspace_id=ws
    )
    ck = p.meta.get(Checkpoint, ck.id)
    rev = p.meta.get(DatasetRevision, ck.dataset_revision_id)
    mine = [e for e in rev.episode_ids if (p.meta.get(Episode, e).derived_from or e) == rescued]
    assert len(mine) == 1, "the rescued episode is in the checkpoint's revision"

    # the frames that trained: the person's takeover frames are in, pause, sync and blend frames are not
    view = training_view(Datasets.from_platform(p, index=Index(p.home / "index")), rev)
    frames = view.episode_frames(mine[0])
    phases = {f.takeover_phase for f in frames}
    assert {"takeover_start", "correcting", "handback"} <= phases, phases
    assert not phases & NON_TRAINING_PHASES, phases
    human = [f for f in frames if f.control_source == "human"]
    assert human and {f.takeover_phase for f in human} <= {"takeover_start", "correcting", "handback"}
    took = r.report["arms"]["follower"]["phases"]
    assert len([f for f in frames if f.takeover_phase == "correcting"]) == took["correcting"]["train"] > 0
    assert ck.metrics["train/episodes"] == len(rev.episode_ids) and ck.metrics["train/frames"] >= len(frames)


# ---------------------------------------------------------------- an L2 twin reports its residual


def test_an_l2_twin_is_calibrated_against_hidden_parameters_and_reports_its_residual(tmp_path):
    from rplat.eval.acceptance import trace, twin_section
    from rplat.schema import Station, Twin

    home = tmp_path / "home"
    stand = tmp_path / "stand"

    def twin(*args):
        return cli("twin", *args, home=home, fakes=False)

    for args in (
        ("build", "sim6"),
        ("standin", "sim6", "--out", str(stand)),
        ("measure", "sim6", str(stand / "measurement.json")),
    ):
        assert twin(*args).exit_code == 0, args
    assert twin("decide", "sim6", "contact_outcome").exit_code == 1  # L1 may not decide contact outcomes
    cal = cli("--json", "twin", "calibrate", "sim6", home=home, fakes=False)  # its default fit
    assert cal.exit_code == 0, cal.output
    fit = json.loads(cal.stdout)
    assert fit["usable"] and fit["within_tolerance"] and fit["heldout_rms"] <= fit["tolerance"], fit
    wd = next(home.rglob("scene.yaml")).parent
    assert twin("gate", "sim6", "geometry", "-e", str(stand / "geometry.json")).exit_code == 0
    assert twin("gate", "sim6", "contact", "-e", str(wd / "contact_evidence.json")).exit_code == 0
    st = json.loads(cli("--json", "twin", "status", "sim6", home=home, fakes=False).stdout)
    assert st["level"] == "L2" and st["gates_passed"] == ["geometry", "contact"]
    assert st["gate_sources"]["contact"] == f"sysid:{fit['run_id']}"
    assert "allowed at L2" in twin("decide", "sim6", "contact_outcome").output

    # the acceptance report's twin section shows the same residual, traced to the twin record and its station
    p = _platform(home)
    (sta,) = p.meta.find(Station, name="sim6")
    (rec,) = p.meta.find(Twin, station_id=sta.id)
    section, nums = twin_section(p, sta, sta.workspace_id)
    assert section["level"] == "L2" and section["twin_id"] == rec.id and section["notes"] == [], section
    got = {n.name: n.value for n in nums}
    assert got["twin.heldout_rms_m"] == pytest.approx(fit["heldout_rms"])
    assert got["twin.tolerance_m"] == pytest.approx(fit["tolerance"])
    kept, reached, lost = trace(p.meta, sta.workspace_id, nums)
    assert lost == [] and len(kept) == len(nums) and {"twin", "station"} <= set(reached[rec.id])


# ---------------------------------------------------------------- a station survives a network cut


@local
def test_a_station_keeps_running_through_a_network_cut_and_then_syncs(tmp_path):
    from sync_kit import Net, assert_same, server_platform

    from rplat.cli.demo import demo_wiring
    from rplat.schema import Episode, Session
    from rplat.station import snapshot as snap
    from rplat.station.buffer import Outbox, outbox_path
    from rplat.station.loop import run_sim_session
    from rplat.store.sync import Syncer

    station = _platform(tmp_path / "station")
    net = Net()
    server = server_platform(tmp_path / "server", net)

    def connect():
        net.check()
        return server

    syncer = Syncer(station, Outbox(outbox_path(station.home)), "srv_v1", connect)
    wiring, _ = demo_wiring("sim7", "http")  # the v1 station: the 7 joint arm, its policy behind a server
    seen, during = [], []

    def between(res):
        seen.append(res.episode_id)
        if len(seen) == 1:
            assert syncer.drain(0).exit_code in (0, 3)  # the server is up: what exists so far goes now
            net.up = False  # the network drops mid-session
        elif len(seen) == 2:
            during.append(syncer.drain(0))  # a pass while it is down: everything stays buffered

    r = run_sim_session(
        station,
        dataclasses.replace(wiring, control_hz=50.0),
        episodes=3,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        episode_s=0.5,
        sim_time=True,
        threaded=False,
        policy_name="scripted",
        on_episode=between,
    )
    assert r.stopped is None and len(r.episodes) == 3 and r.file_state == "sealed and indexed"
    assert during[0].exit_code == 3 and "server unreachable" in during[0].stopped, during[0].to_dict()
    net.up = True  # the network is back
    assert server.meta.try_get(Session, r.session_id) is None  # nothing of the session reached the server while down
    rep = syncer.drain(0)
    assert rep.exit_code == 0, rep.to_dict()
    assert_same(station, server)
    ses = server.meta.get(Session, r.session_id)
    assert sorted(e.id for e in server.meta.find(Episode, session_id=r.session_id)) == sorted(seen)
    assert ses.raw_sha256 and syncer.verify()["same"]
    assert syncer.drain(0).exit_code == 0 and syncer.verify()["same"]  # a replayed sync changes nothing


# ---------------------------------------------------------------- the stage test's wall time


@pytest.mark.skipif(
    os.environ.get("RPLAT_B15_LIVE") != "1",
    reason="set RPLAT_B15_LIVE=1 to run the whole stage test once, serially, against its 15 minute budget",
)
def test_the_whole_stage_test_runs_within_its_budget(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "RPLAT_B15_LIVE"}
    started, load = time.time(), os.getloadavg()
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            __file__,
            "-q",
            "-p",
            "no:randomly",
            "-p",
            "no:cacheprovider",
            "-k",
            "not within_its_budget",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=BUDGET_S * 2,
    )
    wall, after = time.time() - started, os.getloadavg()
    print(
        f"\ntest_v1 wall time {wall:.1f} s, load average {load[0]:.2f} before, {after[0]:.2f} after\n"
        + r.stdout[-2000:],
        file=sys.stderr,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
    assert wall < BUDGET_S, wall
