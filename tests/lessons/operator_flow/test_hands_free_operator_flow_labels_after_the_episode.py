"""Lesson (PLAN.md section 6, Takeover): hands-free operator flow, labels after the episode.

At the rescue console the person's hands are on the leader arm: claiming, taking over and handing back are one tap
each, with nothing to type and nothing to pick, and the label is asked for only by the resolve form, which never
needs the arm and stays open after the arm is back with the policy."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "web"))

from test_pages import Page  # noqa: E402
from web_kit import HTML, ORIGIN, WS, build_site  # noqa: E402

SES = "ses_0000000000000001"


def site_with_sim6(tmp_path):
    from rplat.api.local_owner import ensure_local_owner
    from rplat.data.index import Index
    from rplat.platform import Platform
    from rplat.rescue.escalation import Ladder, run_rescue_session, sim_availability
    from rplat.rescue.queue import RescueQueue
    from rplat.rescue.takeover import TakeoverSettings
    from rplat.safety import reset_stations
    from rplat.station.discovery import SimWiring

    home = tmp_path / "home"
    plat = Platform.ephemeral(home)
    with Index(plat.home / "index").locked():
        ensure_local_owner(plat.meta)
    reset_stations()
    try:  # one short sim-time run enrolls sim6, as `rplat rescue run` does
        run_rescue_session(
            plat,
            SimWiring(station="sim6"),
            workspace_id=WS,
            queue=RescueQueue(plat.meta, WS),
            ladder=Ladder(sim_availability(in_episode=False)),
            rescuer=None,
            settings=TakeoverSettings(leader_drive=True),
            episodes=1,
            episode_s=1.0,
            sim_time=True,
            allow_fakes=True,
        )
    finally:
        reset_stations()
    return build_site(home)


def fields(html: str, action: str) -> dict[str, list[str]]:
    """The inputs of the form posting to ``action``: name to types, in order."""
    import re

    form = re.search(r'<form[^>]*action="' + re.escape(action) + r'"[^>]*>(.*?)</form>', html, re.S)
    assert form, action
    out: dict[str, list[str]] = {}
    for tag in re.findall(r"<(?:input|textarea|select)[^>]*>", form.group(1)):
        name = re.search(r'name="([^"]+)"', tag)
        kind = re.search(r'type="([^"]+)"', tag)
        if name:
            out.setdefault(name.group(1), []).append(kind.group(1) if kind else tag.split()[0][1:])
    return out


def test_take_and_hand_back_are_one_tap_each_and_the_label_comes_after(tmp_path):
    from rplat.rescue.queue import RescueQueue

    site = site_with_sim6(tmp_path)
    sid = site.station_id
    q = RescueQueue(site.plat.meta, WS)
    e, _ = q.request(sid, station="sim6", rung="operator_rescue", cause="stuck", monitor="stuck", session_id=SES)
    report = {"session_id": SES, "console": True, "request_id": e.request_id}
    q.report(sid, {"state": "autonomous", **report})
    c = site.client("op")
    screen = f"/web/workspaces/{WS}/stations/{sid}/rescue"
    act = f"{screen}/"

    def tap(step: str) -> str:
        page = c.get(screen, headers=HTML).text
        assert fields(page, act + step) == {"request_id": ["hidden"]}, step  # nothing to type, nothing to pick
        r = c.post(
            act + step, data={"request_id": e.request_id}, headers={**HTML, "origin": ORIGIN}, follow_redirects=False
        )
        assert r.status_code == 303, (step, r.text)
        return c.get(r.headers["location"], headers=HTML).text

    page = tap("claim")
    assert ("POST", act + "resolve") in Page(page).forms  # the label may come whenever the person is free
    tap("takeover")
    q.report(sid, {"state": "correcting", **report})
    page = tap("handback")
    q.report(sid, {"state": "autonomous", **report})
    page = c.get(screen, headers=HTML).text
    assert "The policy drives" in page and ("POST", act + "resolve") in Page(page).forms
    labels = fields(page, act + "resolve")
    assert labels["request_id"] == ["hidden"] and set(labels["label"]) == {"radio"}  # pick one, no typing needed
    r = c.post(
        act + "resolve",
        data={"request_id": e.request_id, "label": "stuck"},
        headers={**HTML, "origin": ORIGIN},
        follow_redirects=False,
    )
    assert r.status_code == 303
    assert q.look(sid).history[0]["how"] == "stuck"
