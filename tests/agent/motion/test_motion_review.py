"""C08: a review is a person's. The agent itself (a shell holding its key, an agent member, the member behind the
author's key), no member at all, and a member who may not run motion are all refused, recorded; a review that once
counted stops counting when its member loses the right."""
from __future__ import annotations

import pytest
from _helpers.agent_motion_kit import NO_AGENT, refusals

from rplat.agent import motion as M
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


def _member(platform, owner, kind="person", roles=("engineer",), subject=None, name="someone", stations=()):
    from rplat.schema import Member, Role

    m = platform.meta.put(Member(workspace_id=WS, kind=kind, display_name=name,
                                 login_subject=subject or f"fake:{name}"))  # a login subject: a live member
    for r in roles:
        platform.meta.put(Role(workspace_id=WS, member_id=m.id, name=r, granted_by=owner, station_ids=tuple(stations)))
    return m.id


def test_an_operator_reviews_only_for_a_station_it_may_start(platform, submit, owner, enrolled):
    """session:start counts on the station it is assigned to, never on another one or on none."""
    from rplat.schema import Station

    sha = submit()
    other = platform.meta.put(Station(workspace_id=WS, name="bench-1")).id
    for name, stations in (("op-none", ()), ("op-other", (other,))):
        op = _member(platform, owner, roles=("operator",), name=name, stations=stations)
        with pytest.raises(M.MotionRefused, match="needs session:start on station .*, or sim:run or station:assign"):
            _reviewed_by(platform, sha, op)
    here = _member(platform, owner, roles=("operator",), name="op-here", stations=(enrolled.station.id,))
    assert _reviewed_by(platform, sha, here)["reviews"]["ok"]


def _reviewed_by(platform, sha, member_id, env=NO_AGENT):
    return M.review(platform, sha, member_id=member_id, workspace_id=WS, approve=True, env=env)


def test_a_shell_holding_an_agent_key_cannot_review(platform, submit, owner, run, motion_watch):
    sha = submit()
    with pytest.raises(M.MotionRefused, match="RPLAT_AGENT_KEY is set in this shell"):
        _reviewed_by(platform, sha, owner, env={"RPLAT_AGENT_KEY": "anything"})
    with pytest.raises(M.MotionRefused, match="RPLAT_AGENT_KEY is set"):  # even blank: the shell is the agent's
        _reviewed_by(platform, sha, owner, env={"RPLAT_AGENT_KEY": ""})
    assert [e.data["stage"] for e in refusals(platform, "review")] == ["review", "review"]
    with pytest.raises(M.MotionRefused, match="not reviewed"):
        run(sha)
    assert motion_watch.starts == 0


@pytest.mark.parametrize("who, why", [(None, "no member is named"), ("", "no member is named"),
                                      ("   ", "no member is named"), ("mem_000000000000zzzz", "not a live member")])
def test_no_member_cannot_review(platform, submit, owner, who, why):
    sha = submit()
    with pytest.raises(M.MotionRefused, match=why):
        _reviewed_by(platform, sha, who)
    assert refusals(platform, "review")


def test_an_agent_member_cannot_review(platform, submit, owner):
    sha = submit()
    agent = _member(platform, owner, kind="agent", roles=("admin",), name="experimenter")
    with pytest.raises(M.MotionRefused, match="is an agent"):
        _reviewed_by(platform, sha, agent)


def test_the_member_behind_the_authors_key_cannot_review(platform, submit, owner):
    sha = submit()
    key_id = M.load(platform, WS, sha).doc["author"]["key_id"]
    me = _member(platform, owner, subject=f"agent:{key_id}", name="key holder")
    with pytest.raises(M.MotionRefused, match="author's key"):
        _reviewed_by(platform, sha, me)


def test_a_member_whose_roles_may_not_run_motion_cannot_review(platform, submit, owner):
    sha = submit()
    viewer = _member(platform, owner, roles=(), name="viewer")
    with pytest.raises(M.MotionRefused, match="needs session:start on station .*, or sim:run or station:assign"):
        _reviewed_by(platform, sha, viewer)
    engineer = _member(platform, owner, roles=("engineer",), name="engineer")
    assert _reviewed_by(platform, sha, engineer)["reviews"]["ok"]


def test_a_member_of_another_workspace_cannot_review(platform, submit, owner):
    from rplat.schema import Member, Role, Workspace, new_id

    sha = submit()
    other = new_id("ws")
    platform.meta.put(Workspace(id=other, workspace_id=other, name="elsewhere"))
    stranger = platform.meta.put(Member(workspace_id=other, kind="person", display_name="stranger",
                                        login_subject="fake:stranger")).id
    platform.meta.put(Role(workspace_id=other, member_id=stranger, name="admin", granted_by=stranger))
    with pytest.raises(M.MotionRefused, match="not a live member"):
        _reviewed_by(platform, sha, stranger)


def test_an_approval_stops_counting_when_its_member_is_removed(platform, submit, owner, run, motion_watch):
    from rplat.schema import Member

    sha = submit()
    eng = _member(platform, owner, roles=("engineer",), name="engineer")
    _reviewed_by(platform, sha, eng)
    platform.meta.update(Member, eng, login_subject=None)  # removed: no longer a live member
    with pytest.raises(M.MotionRefused, match="not reviewed"):
        run(sha)
    assert motion_watch.starts == 0


def test_a_review_of_bytes_that_changed_is_refused_and_records_nothing_approved(platform, submit, owner):
    from _helpers.agent_motion_kit import flip_one_byte

    from rplat.schema import Event

    sha = submit()
    flip_one_byte(platform, sha)
    with pytest.raises(M.MotionRefused, match="changed after it was submitted"):
        _reviewed_by(platform, sha, owner)
    assert not platform.meta.find(Event, type=M.EV_REVIEWED)


def test_a_review_of_an_artifact_never_submitted_is_refused(platform, enrolled, owner):
    with pytest.raises(M.MotionRefused, match="no agent motion"):
        _reviewed_by(platform, "0" * 64, owner)


def test_a_rejection_after_the_checks_and_before_the_first_command_refuses(platform, approved, run, owner,
                                                                          monkeypatch, motion_watch):
    """Deterministic interleaving: a person rejects the bytes between ``ready`` and the run; the reviews read again
    as the skills are made refuse it before System 0 starts."""
    from rplat.agent import cell

    real = cell.run_plan_session

    def rejected_then_run(*a, **k):
        M.review(platform, approved, member_id=owner, workspace_id=WS, approve=False, env=NO_AGENT)
        return real(*a, **k)

    monkeypatch.setattr(cell, "run_plan_session", rejected_then_run)
    with pytest.raises(M.MotionRefused, match="was rejected by"):
        run(approved)
    assert motion_watch.starts == 0 and motion_watch.writes == 0
