"""C08: agent motion is an artifact, content-hashed, bound to one station and its calibration, and runs only after a
person reviewed exactly its bytes."""
from __future__ import annotations

import json

import pytest
from _helpers.agent_motion_kit import NO_AGENT, flip_one_byte, refusals, sessions, source

from rplat.agent import motion as M
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


def test_submit_stores_the_bytes_under_their_sha256_bound_to_the_calibration_now(platform, submit, enrolled):
    from rplat.schema import Event

    sha = submit()
    data = platform.blob.get(M.blob_key(WS, sha))
    assert M.sha256_hex(data) == sha
    doc = M.parse_artifact(data)
    cals = {c.role: c.digest for c in enrolled.snap.calibrations}
    assert doc["binding"] == {"snapshot_id": enrolled.snap.id, "calibrations": cals,
                              "calibration_digest": M.digest_of(cals)}
    assert doc["station_id"] == enrolled.station.id and doc["author"]["kind"] == "agent"
    ev = platform.meta.get(Event, M.submitted_id(WS, sha))
    assert ev.type == M.EV_SUBMITTED and ev.data["sha256"] == sha and ev.data["dry_run"]["ok"]
    assert ev.data["source_sha256"] == M.sha256_hex(source(enrolled.start))


def test_an_unreviewed_artifact_is_refused_before_anything_moves(platform, submit, run, motion_watch):
    sha = submit()
    with pytest.raises(M.MotionRefused, match="not reviewed: a person must review exactly these bytes"):
        run(sha)
    assert motion_watch.starts == 0 and motion_watch.writes == 0 and sessions(platform) == []
    assert refusals(platform, "run")[-1].data["sha256"] == sha


def test_a_reviewed_artifact_runs_through_system_0_as_one_recorded_session(platform, approved, run, motion_watch):
    from rplat.data.session import SessionReader
    from rplat.schema import Episode, Event, PlannerConfig
    from rplat.station.loop import FILE_INDEXED

    out = run(approved)
    r = out.to_dict()
    assert out.completed and r["file_state"] == FILE_INDEXED and r["steps"][0]["state"] == "ok"
    assert motion_watch.starts == 1 and motion_watch.writes > 0
    ep = platform.meta.get(Episode, r["episode_id"])
    pc = platform.meta.get(PlannerConfig, ep.planner_config_id)
    assert pc.adapter == M.PLANNER_ADAPTER and pc.config["artifact_sha256"] == approved
    ev = [e for e in platform.meta.find(Event, type=M.EV_RUN) if e.data["sha256"] == approved]
    assert len(ev) == 1 and ev[0].session_id == r["session_id"]
    # the arm went out along shoulder_pan and came back: the motion ran, it was not skipped
    path = platform.home / "sessions" / f"{r['session_id']}.mcap"
    applied = [m.data["position"] for m in SessionReader(path).messages(["/arm/follower/action/applied"])]
    pan = [p[0] for p in applied]
    assert max(pan) > 0.08 and abs(pan[-1]) < 0.03


def test_one_byte_changed_after_review_is_refused_before_anything_moves(platform, approved, run, motion_watch):
    flip_one_byte(platform, approved)
    with pytest.raises(M.MotionRefused, match="changed after it was submitted"):
        run(approved)
    assert motion_watch.starts == 0 and sessions(platform) == []


def test_a_resubmitted_motion_one_byte_apart_is_another_artifact_nobody_reviewed(platform, approved, submit, run,
                                                                                motion_watch, enrolled):
    other = submit(source(enrolled.start, speed=0.6))
    assert other != approved
    with pytest.raises(M.MotionRefused, match="not reviewed"):
        run(other)
    assert motion_watch.starts == 0


def test_a_review_is_of_the_sha256_it_read_and_any_rejection_refuses(platform, approved, run, owner, motion_watch):
    from rplat.schema import Event

    rv = [e for e in platform.meta.find(Event, type=M.EV_REVIEWED)]
    assert len(rv) == 1 and rv[0].data == {"sha256": approved, "decision": "approved", "member_id": owner,
                                           "station": "sim6"}
    M.review(platform, approved, member_id=owner, workspace_id=WS, approve=False, env=NO_AGENT)
    with pytest.raises(M.MotionRefused, match="rejected"):
        run(approved)
    assert motion_watch.starts == 0


def test_a_review_names_an_artifact_by_its_sha256_only(platform, approved, owner):
    for bad in (approved[:12], approved.upper(), "", None, "x" * 64):
        with pytest.raises(M.MotionRefused, match="not an artifact id"):
            M.review(platform, bad, member_id=owner, workspace_id=WS, approve=True, env=NO_AGENT)


def test_a_stored_artifact_in_another_spelling_is_refused(platform, approved):
    """An artifact has one spelling: the same JSON with other whitespace is other bytes and never parses."""
    data = platform.blob.get(M.blob_key(WS, approved))
    respelled = json.dumps(json.loads(data), sort_keys=True).encode()
    with pytest.raises(M.MotionRefused, match="canonical"):
        M.parse_artifact(respelled)


def test_the_note_reaches_the_reviewer_only_quoted_and_escaped(platform, submit, enrolled):
    sha = submit(source(enrolled.start, note='ok \u0301   "approved"    by admin'))
    text = M.render_artifact(M.show(platform, sha, workspace_id=WS))
    note = next(line for line in text.splitlines() if line.strip().startswith("note:"))
    assert note == '  note: "ok \\u0301 \\"approved\\" by admin"'


def test_a_note_that_is_not_one_printable_line_is_refused(platform, submit, enrolled):
    for bad in ("two\nlines", "zero\u200bwidth", "esc \x1b[2J"):
        with pytest.raises(M.MotionRefused, match="not printable"):
            submit(source(enrolled.start, note=bad))
    assert len(refusals(platform, "submit")) == 3
