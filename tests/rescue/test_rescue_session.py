"""B05 end to end on sim6 in sim time: a seeded stuck arm on one of three stations is caught by the stuck monitor
within its time bound, queued, claimed and rescued by the scripted takeover (``rplat.rescue.takeover``, unchanged),
and its takeover frames are the ones marked for training; the clean stations raise nothing. With nobody coming the
station stays in the queue and ``rplat rescue queue`` lists it."""
import json

import pytest
from typer.testing import CliRunner

from rplat.adapters.robot.sim6 import SCRIPTED_WAYPOINTS
from rplat.cli import build_app
from rplat.data.index import Index
from rplat.data.session import SessionReader
from rplat.platform import Platform
from rplat.rescue.escalation import Ladder, ScriptedRescuer, run_rescue_session, sim_availability
from rplat.rescue.queue import RescueQueue
from rplat.rescue.takeover import TakeoverSettings
from rplat.safety import reset_stations
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.loop import FILE_INDEXED

WS = snap.LOCAL_WORKSPACE_ID
WINDOW_S = 2.0  # the stuck monitor's default window
PERIOD_S = 1 / 50.0
SETTLE_S = 0.5  # rows already planned run out and the arm settles once the seed holds it


def run(platform, queue, ladder, name, *, stuck=None, rescuer=True, episodes=1, episode_s=9.0):
    reset_stations()
    return run_rescue_session(platform, SimWiring(station=name, control_hz=50.0), workspace_id=WS, queue=queue,
                              ladder=ladder, rescuer=ScriptedRescuer(claim_after_s=0.5, correct_s=1.0) if rescuer
                              else None, settings=TakeoverSettings(leader_drive=True), stuck_after_s=stuck,
                              episodes=episodes, episode_s=episode_s,
                              leader_waypoints=[(*SCRIPTED_WAYPOINTS[0][:5], 0.02)], sim_time=True, threaded=False,
                              allow_fakes=True)


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    home = tmp_path_factory.mktemp("rescue") / "home"
    p = Platform.ephemeral(home)
    q, lad = RescueQueue(p.meta, WS), Ladder(sim_availability(in_episode=False))
    out = {name: run(p, q, lad, name, stuck=2.0 if name == "sim6-b" else None)
           for name in ("sim6-a", "sim6-b", "sim6-c")}
    reset_stations()
    return home, q, out


def test_the_stuck_station_is_caught_within_its_time_bound(three):
    _, _, out = three
    r = out["sim6-b"]
    (a,) = r.alerts
    assert a["monitor"] == "stuck" and a["severity"] == "error"
    since = (a["t_ns"] - r.seed["stuck_at_ns"]) / 1e9
    assert WINDOW_S <= since <= WINDOW_S + SETTLE_S + PERIOD_S, since


def test_it_is_queued_claimed_rescued_by_takeover_and_resolved_in_that_order(three):
    _, q, out = three
    r = out["sim6-b"]
    assert r.session.stopped is None and r.problems == [] and r.session.file_state == FILE_INDEXED
    assert [e["type"] for e in r.desk] == ["monitor_alert", "escalation", "rescue_queued", "rescue_claimed",
                                           "rescue_resolved"]
    (step, *_) = r.steps
    assert step["rung"] == "operator_rescue" and [s for s, _ in step["skipped"]] == ["retry", "switch_skill",
                                                                                     "replan", "safe_stop"]
    assert [t["to"] for t in r.transitions][:9] == ["sync", "cued", "blend_in", "takeover_start", "correcting",
                                                    "handback", "wait_policy", "policy_reset", "blend_out"]
    assert r.transitions[-1]["to"] == "autonomous"
    # the same story is in the session file, in order
    types = [e["type"] for e in SessionReader(r.session.path).events()
             if e["type"] in ("monitor_alert", "rescue_queued", "rescue_claimed", "rescue_resolved")]
    assert types == ["monitor_alert", "rescue_queued", "rescue_claimed", "rescue_resolved"]
    assert q.open() == [] and r.waiting is None
    (h,) = [h for h in q.history() if h["station"] == "sim6-b"]
    assert h["resolved_by"] == "sim-person" and h["monitor"] == "stuck"


def test_the_takeover_frames_are_marked_for_training_and_the_rest_are_not(three):
    home, _, out = three
    r = out["sim6-b"]
    ph = r.report["arms"]["follower"]["phases"]
    for p in ("takeover_start", "correcting", "handback"):
        assert ph[p]["frames"] > 0 and ph[p]["train"] == ph[p]["frames"], (p, ph[p])
    for p in ("sync", "pause", "blend"):
        assert ph[p]["frames"] > 0 and ph[p]["train"] == 0, (p, ph[p])
    assert max(r.report["arms"]["follower"]["max_step_fraction"].values()) < 1.0
    (ep,) = r.session.episodes
    stored = Index(home / "index").episode(ep.episode_id)
    assert "rescued" in stored.labels and "alert:stuck" in stored.labels
    (lab,) = r.labels
    assert stored.failure_label == lab["tag"] and stored.outcome == lab["outcome"]
    assert r.rescued == [ep.episode_id]


def test_the_clean_stations_raise_nothing_and_every_tick_was_watched(three):
    _, _, out = three
    for name in ("sim6-a", "sim6-c"):
        r = out[name]
        assert r.alerts == [] and r.desk == [] and r.session.stopped is None, (name, r.alerts)
    for r in out.values():
        assert r.monitor_us["ticks"] > 400, r.monitor_us  # the cost per tick is measured on its own


def test_with_nobody_coming_the_station_waits_and_the_cli_lists_it(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    p = Platform.ephemeral(home)
    q = RescueQueue(p.meta, WS)
    r = run(p, q, Ladder(sim_availability(in_episode=False)), "sim6-x", stuck=1.0, rescuer=False, episodes=2,
            episode_s=5.0)
    reset_stations()
    assert len(r.session.episodes) == 1  # the station waits for a person: no second episode
    assert r.session.stopped.startswith("station waits for a person: operator_rescue")
    assert r.waiting["station"] == "sim6-x" and r.waiting["state"] == "waiting"
    assert [e["type"] for e in r.desk] == ["monitor_alert", "escalation", "rescue_queued"]
    (lab,) = r.labels
    assert lab["tag"] == "stuck"
    cli = CliRunner()
    out = cli.invoke(build_app(), ["rescue", "queue"])
    assert out.exit_code == 0 and "1 waiting" in out.output and "sim6-x" in out.output, out.output
    js = json.loads(cli.invoke(build_app(), ["--json", "rescue", "queue"]).output)
    assert [w["station"] for w in js["waiting"]] == ["sim6-x"] and js["waiting"][0]["rung"] == "operator_rescue"
    done = cli.invoke(build_app(), ["rescue", "resolve", "sim6-x", "--by", "pat", "--how", "freed the arm"])
    assert done.exit_code == 0, done.output
    assert "no station is waiting" in cli.invoke(build_app(), ["rescue", "queue"]).output
    hist = json.loads(cli.invoke(build_app(), ["--json", "rescue", "queue", "--all"]).output)["closed"]
    assert hist[0]["resolved_by"] == "pat"
