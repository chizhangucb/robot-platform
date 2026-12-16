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


# ---------------------------------------------------------------- round 1: every episode is labelled, however it ended


def mid_correcting(monkeypatch, act):
    """Run ``act(operator)`` once, on the loop's thread, 0.3 s into the sim person's correction."""
    from rplat.rescue import escalation as esc

    real, fired = esc._RescueOperator.poll, []

    def poll(self, state, episode_s, in_state_s):
        out = real(self, state, episode_s, in_state_s)
        if state == "correcting" and in_state_s > 0.3 and not fired:
            fired.append(True)
            act(self)
        return out

    monkeypatch.setattr(esc._RescueOperator, "poll", poll)
    return fired


def stored(home, session_id):
    return {e.id: e for e in Index(home / "index").episodes(session_id)}


def ctrl_c(_):
    raise KeyboardInterrupt


@pytest.mark.parametrize("how, tag", [("stop", "stopped"), ("ctrl_c", "aborted")])
def test_an_episode_a_stop_or_ctrl_c_ended_mid_rescue_still_gets_every_label(tmp_path, monkeypatch, how, tag):
    from rplat.station.loop import SessionInterrupted

    home = tmp_path / "home"
    p = Platform.ephemeral(home)
    q = RescueQueue(p.meta, WS)
    fired = mid_correcting(monkeypatch, ctrl_c if how == "ctrl_c" else
                           lambda op: op.desk.hold("a person pressed stop mid-rescue"))
    if how == "ctrl_c":
        with pytest.raises(SessionInterrupted) as e:
            run(p, q, Ladder(sim_availability(in_episode=False)), "sim6-k", stuck=2.0)
        out = e.value.result
    else:
        out = run(p, q, Ladder(sim_availability(in_episode=False)), "sim6-k", stuck=2.0).session
        assert out.stopped.startswith("Stopped"), out.stopped
    reset_stations()
    assert fired and out.file_state == FILE_INDEXED and out.episodes == []  # run_episode never returned
    (ep,) = stored(home, out.session_id).values()
    assert ep.failure_label == tag and ep.outcome == "unknown"
    assert {"alert:stuck", "rescued"} <= set(ep.labels), ep.labels
    assert "needs_review" in ep.validity_flags, ep.validity_flags
    # the sim person's claim is given back by its own id: a real person sees the station waiting
    assert [(e.station, e.state) for e in q.open()] == [("sim6-k", "waiting")]


def test_a_console_close_mid_takeover_is_no_failure_and_the_rescue_is_still_recorded(tmp_path, monkeypatch):
    home = tmp_path / "home"
    p = Platform.ephemeral(home)
    q, console = RescueQueue(p.meta, WS), RescueQueue(p.meta, WS)

    def close(op):  # the claimant's own name, at a console, closes the request the takeover is for
        cur = console.current(op.desk.station_id)
        console.resolve(op.desk.station_id, "sim-person", "cleared it at the console", request_id=cur.request_id)

    mid_correcting(monkeypatch, close)
    r = run(p, q, Ladder(sim_availability(in_episode=False)), "sim6-c2", stuck=2.0)
    reset_stations()
    assert r.session.stopped is None and r.problems == [], (r.session.stopped, r.problems)
    assert [e["type"] for e in r.desk][-1] == "rescue_resolve_skipped"
    (ep,) = r.session.episodes
    assert r.rescued == [ep.episode_id] and "rescued" in stored(home, r.session.session_id)[ep.episode_id].labels
    assert q.open() == [] and [h["how"] for h in q.history()] == ["cleared it at the console"]


def test_a_second_ctrl_c_while_labelling_lands_after_that_episode_s_writes_and_ends_the_run(tmp_path, monkeypatch):
    import os
    import signal

    from rplat.station.loop import SessionInterrupted

    home = tmp_path / "home"
    p = Platform.ephemeral(home)
    real, calls = Index.add_label, []

    def add_label(self, episode_id, key, value, **kw):
        if not calls:
            os.kill(os.getpid(), signal.SIGINT)  # held: it waits for this episode's writes
        calls.append((episode_id, key, value))
        return real(self, episode_id, key, value, **kw)

    monkeypatch.setattr(Index, "add_label", add_label)
    with pytest.raises(SessionInterrupted) as e:
        run(p, RescueQueue(p.meta, WS), Ladder(sim_availability(in_episode=False)), "sim6-l", episodes=2,
            episode_s=3.0)
    monkeypatch.setattr(Index, "add_label", real)
    reset_stations()
    out = e.value.result
    assert len(out.episodes) == 2 and out.file_state == FILE_INDEXED
    first, second = (stored(home, out.session_id)[ep.episode_id] for ep in out.episodes)
    assert [c[0] for c in calls] == [first.id] * len(calls) and calls  # the second episode was never started on
    assert first.outcome == out.episodes[0].outcome != "unknown"  # the first one's writes all landed
    assert second.outcome == "unknown" and second.failure_label is None
