"""B06 end to end, in real time: a sim6 station runs with its monitors on and a stuck arm seeded, and a person at the
console (an Operator holding it, through the API the browser's forms post to) claims the request, takes the arm over,
hands it back and resolves it with a label. The takeover goes through the takeover machine and System 0, the episode
resumes under the policy, the session file and the index record the rescue, and the failures list shows it."""

from __future__ import annotations

import threading
import time

from web_kit import ORIGIN, WS

SAME = {"origin": ORIGIN}


def test_a_person_at_the_console_rescues_a_stuck_sim_station_and_the_episode_resumes(fresh_site):
    from rplat.adapters.robot.sim6 import SCRIPTED_WAYPOINTS
    from rplat.config import Config
    from rplat.data.index import Index
    from rplat.data.session import SessionReader
    from rplat.platform import Platform
    from rplat.rescue.escalation import ConsoleRescuer, Ladder, run_rescue_session, sim_availability
    from rplat.rescue.queue import RescueQueue
    from rplat.rescue.takeover import TakeoverSettings
    from rplat.safety import reset_stations
    from rplat.station.discovery import SimWiring

    sid = fresh_site.station_id
    c = fresh_site.client("op")
    url = f"/workspaces/{WS}/stations/{sid}/rescue"
    said: list[tuple[str, float]] = []
    failed: list[str] = []

    def until(what, ok, limit_s):
        end = time.monotonic() + limit_s
        while time.monotonic() < end:
            v = c.get(url).json()
            if ok(v):
                return v
            time.sleep(0.03)
        raise AssertionError(f"waited {limit_s} s for {what}; last {c.get(url).json()}")

    def state(v):
        return (v.get("report") or {}).get("state")

    def person():
        try:
            v = until(
                "a request and a listening run",
                lambda v: v["request"] and state(v) == "autonomous" and v["report"].get("request_id"),
                20,
            )
            rid = v["request"]["request_id"]
            for step in ("claim", "takeover"):
                r = c.post(f"{url}/{step}", json={"request_id": rid}, headers=SAME)
                assert r.status_code == 200, (step, r.text)
                said.append((step, time.monotonic()))
            until("the arm", lambda v: state(v) == "correcting", 15)
            said.append(("correcting", time.monotonic()))
            time.sleep(0.5)
            r = c.post(f"{url}/handback", json={"request_id": rid}, headers=SAME)
            assert r.status_code == 200, r.text
            asked = time.time_ns()
            until("the policy again", lambda v: state(v) == "autonomous" and v["report"]["ns"] > asked, 15)
            said.append(("resumed", time.monotonic()))
            r = c.post(
                f"{url}/resolve", json={"request_id": rid, "label": "stuck", "note": "freed the wrist"}, headers=SAME
            )
            assert r.status_code == 200, r.text
            said.append(("resolve", time.monotonic()))
        except BaseException as e:  # noqa: BLE001 (reported by the test's main thread)
            failed.append(f"{type(e).__name__}: {e}")

    t = threading.Thread(target=person, daemon=True)
    t.start()
    platform = Platform(Config(home=fresh_site.home, allow_fakes=True))
    reset_stations()
    try:
        r = run_rescue_session(
            platform,
            SimWiring(station="sim6"),
            workspace_id=WS,
            queue=RescueQueue(platform.meta, WS),
            ladder=Ladder(sim_availability(in_episode=False)),
            rescuer=ConsoleRescuer(poll_s=0.05),
            settings=TakeoverSettings(leader_drive=True),
            stuck_after_s=1.0,
            episodes=1,
            episode_s=16.0,
            leader_waypoints=[(*SCRIPTED_WAYPOINTS[0][:5], 0.02)],
            sim_time=False,
            threaded=True,
            allow_fakes=True,
        )
    finally:
        reset_stations()
    t.join(30)
    assert not failed, failed
    assert [s for s, _ in said] == ["claim", "takeover", "correcting", "resumed", "resolve"]
    why = (r.session.stopped, r.problems, r.desk, said)
    assert r.problems == [], why
    me = fresh_site.app.state.access.authorize(fresh_site.token("op"), WS, "station:read").member_id
    desk = [(e["type"], e.get("by"), e.get("request_id")) for e in r.desk if e["type"].startswith("rescue_")]
    rid = desk[0][2]
    assert desk[:6] == [
        ("rescue_queued", None, rid),
        ("rescue_claimed", me, rid),
        ("rescue_takeover_asked", me, rid),
        ("rescue_handback_asked", me, rid),
        ("rescue_handed_back", me, rid),
        ("rescue_resolved", me, rid),
    ], why
    # after the rescue the policy drives on; should the arm stall again later in the episode (real time, a loaded
    # machine), that is a new request of its own, and the run then stops honestly waiting for a person
    if desk[6:]:
        assert [d[0] for d in desk[6:]] == ["rescue_queued"] and desk[6][2] != rid, why
        assert r.session.stopped.startswith("station waits for a person"), why
    else:
        assert r.session.stopped is None, why
    to = [x["to"] for x in r.transitions]
    assert (
        to[:9]
        == [
            "sync",
            "cued",
            "blend_in",
            "takeover_start",
            "correcting",
            "handback",
            "wait_policy",
            "policy_reset",
            "blend_out",
        ]
        and to[9] == "autonomous"
    ), to
    (ep,) = r.session.episodes
    assert ep.end_reason == "finished" and r.rescued == [ep.episode_id]
    # the file holds the same story, and the index the rescue
    types = [e["type"] for e in SessionReader(r.session.path).events() if e["type"].startswith("rescue_")]
    assert types == [t for t, _, _ in desk]
    stored = Index(fresh_site.home / "index").episode(ep.episode_id)
    assert "rescued" in stored.labels and "alert:stuck" in stored.labels
    ph = r.report["arms"]["follower"]["phases"]
    assert ph["correcting"]["frames"] > 0 and ph["correcting"]["train"] == ph["correcting"]["frames"]
    assert max(r.report["arms"]["follower"]["max_step_fraction"].values()) < 1.0  # no jump at either handover
    # the console and the failures list after
    after = c.get(url).json()
    assert after["report"]["state"] == "ended" and (after["request"] is None) == (not desk[6:])
    assert after["history"][0]["how"] == "stuck: freed the wrist" and after["history"][0]["resolved_by"] == me
    if stored.outcome == "failure" or stored.failure_label is not None:
        row = next(
            x for x in c.get(f"/workspaces/{WS}/failures").json()["episodes"] if x["episode_id"] == ep.episode_id
        )
        assert row["rescued"] and row["rescue"]["how"] == "stuck: freed the wrist"


# ---------------------------------------------------------------- round 1: a cancel, and B05 between episodes


def _console_run(site, person, *, episodes, episode_s=16.0):
    """``person(c, url, until, state)`` on a thread against a real-time console run of sim6 with a stuck arm seeded;
    returns the run's result, the ladder it climbed and what the person thread raised."""
    from rplat.adapters.robot.sim6 import SCRIPTED_WAYPOINTS
    from rplat.config import Config
    from rplat.platform import Platform
    from rplat.rescue.escalation import ConsoleRescuer, Ladder, run_rescue_session, sim_availability
    from rplat.rescue.queue import RescueQueue
    from rplat.rescue.takeover import TakeoverSettings
    from rplat.safety import reset_stations
    from rplat.station.discovery import SimWiring

    c = site.client("op")
    url = f"/workspaces/{WS}/stations/{site.station_id}/rescue"
    failed: list[str] = []

    def until(what, ok, limit_s):
        end = time.monotonic() + limit_s
        while time.monotonic() < end:
            v = c.get(url).json()
            if ok(v):
                return v
            time.sleep(0.03)
        raise AssertionError(f"waited {limit_s} s for {what}; last {c.get(url).json()}")

    def state(v):
        return (v.get("report") or {}).get("state")

    def run():
        try:
            person(c, url, until, state)
        except BaseException as e:  # noqa: BLE001 (reported by the test's main thread)
            failed.append(f"{type(e).__name__}: {e}")

    t = threading.Thread(target=run, daemon=True)
    t.start()
    platform = Platform(Config(home=site.home, allow_fakes=True))
    ladder = Ladder(sim_availability(in_episode=False))
    reset_stations()
    try:
        r = run_rescue_session(
            platform,
            SimWiring(station="sim6"),
            workspace_id=WS,
            queue=RescueQueue(platform.meta, WS),
            ladder=ladder,
            rescuer=ConsoleRescuer(poll_s=0.05),
            settings=TakeoverSettings(leader_drive=True),
            stuck_after_s=1.0,
            episodes=episodes,
            episode_s=episode_s,
            leader_waypoints=[(*SCRIPTED_WAYPOINTS[0][:5], 0.02)],
            sim_time=False,
            threaded=True,
            allow_fakes=True,
        )
    finally:
        reset_stations()
    t.join(30)
    return r, ladder, failed


def _waiting(v, state):
    return v["request"] and state(v) == "autonomous" and v["report"].get("request_id")


def test_a_takeover_handed_back_before_the_person_had_the_arm_is_recorded_as_a_cancel_not_a_rescue(fresh_site):
    from rplat.data.index import Index
    from rplat.data.session import SessionReader

    def person(c, url, until, state):
        rid = until("a request and a listening run", lambda v: _waiting(v, state), 20)["request"]["request_id"]
        for step in ("claim", "takeover"):
            r = c.post(f"{url}/{step}", json={"request_id": rid}, headers=SAME)
            assert r.status_code == 200, (step, r.text)
        until("the take to start", lambda v: state(v) in ("sync", "cued"), 15)
        r = c.post(f"{url}/handback", json={"request_id": rid}, headers=SAME)  # before the person has the arm
        assert r.status_code == 200, r.text
        asked = time.time_ns()
        until("the policy again", lambda v: state(v) == "autonomous" and v["report"]["ns"] > asked, 15)
        r = c.post(f"{url}/resolve", json={"request_id": rid, "label": "missed", "note": "cancelled"}, headers=SAME)
        assert r.status_code == 200, r.text

    r, _, failed = _console_run(fresh_site, person, episodes=1)
    assert not failed, failed
    to = [x["to"] for x in r.transitions]
    assert "correcting" not in to and "wait_policy" in to, to  # the takeover machine cancelled it
    why = (r.session.stopped, r.problems, r.desk, to)
    desk = [e["type"] for e in r.desk if e["type"].startswith("rescue_")]
    assert "rescue_takeover_cancelled" in desk and "rescue_handed_back" not in desk, why
    assert r.rescued == [], why
    (ep, *_) = r.session.episodes
    stored = Index(fresh_site.home / "index").episode(ep.episode_id)
    assert "rescued" not in stored.labels, stored.labels
    file = [e["type"] for e in SessionReader(r.session.path).events() if e["type"].startswith("rescue_")]
    assert "rescue_takeover_cancelled" in file and "rescue_handed_back" not in file


def test_a_request_given_back_after_a_hand_back_stops_the_run_at_the_episode_boundary(fresh_site):
    """Hand back, wait for the policy, give the claim back: the request waits for a person again, so the run stops
    after this episode exactly as it does with no console, and the ladder stays where it climbed."""

    def person(c, url, until, state):
        rid = until("a request and a listening run", lambda v: _waiting(v, state), 20)["request"]["request_id"]
        for step in ("claim", "takeover"):
            r = c.post(f"{url}/{step}", json={"request_id": rid}, headers=SAME)
            assert r.status_code == 200, (step, r.text)
        until("the arm", lambda v: state(v) == "correcting", 15)
        time.sleep(0.3)
        r = c.post(f"{url}/handback", json={"request_id": rid}, headers=SAME)
        assert r.status_code == 200, r.text
        asked = time.time_ns()
        until("the policy again", lambda v: state(v) == "autonomous" and v["report"]["ns"] > asked, 15)
        r = c.post(f"{url}/release", json={"request_id": rid, "why": "not mine after all"}, headers=SAME)
        assert r.status_code == 200, r.text

    r, ladder, failed = _console_run(fresh_site, person, episodes=2)
    assert not failed, failed
    why = (r.session.stopped, r.problems, r.desk)
    desk = [e["type"] for e in r.desk if e["type"].startswith("rescue_")]
    assert "rescue_handed_back" in desk and "rescue_released" in desk, why
    assert len(r.session.episodes) == 1, why  # the second episode never ran under the policy
    assert (r.session.stopped or "").startswith("station waits for a person"), why
    assert r.waiting is not None and r.waiting["state"] == "waiting", why
    assert ladder.level(fresh_site.station_id) == 5, ladder.log  # never climbed down while the request was open
