"""B06: the rescue console and the failures list. Pages render from the store; every form posts to ``/web`` plus an
API route with the same check; a person claims, takes over, hands back and resolves with a label, each write naming
the request it acts on; Operators act only on stations they hold; a takeover is asked only of a simulated station
whose run listens to the console; a station row nobody can read is shown by name and the rest still are."""

from __future__ import annotations

import pytest
from test_pages import Page, _route_for
from web_kit import HTML, ORIGIN, WS

SES = "ses_0000000000000001"
EP = "ep_0000000000000001"
POST = {**HTML, "origin": ORIGIN}
SAME = {"origin": ORIGIN}  # a write from this site (the cookie counts only then)


def queue(site):
    from rplat.rescue.queue import RescueQueue

    return RescueQueue(site.plat.meta, WS)


def seed(site, *, report: bool = True, sta: str | None = None, name: str = "sim6"):
    """A stuck request on the station, and (``report``) a console run listening for it."""
    q = queue(site)
    sta = sta or site.station_id
    e, _ = q.request(
        sta,
        station=name,
        rung="operator_rescue",
        cause="stuck: no joint moved for 2.0 s",
        monitor="stuck",
        session_id=SES,
        episode_id=EP,
    )
    if report:
        q.report(sta, {"state": "autonomous", "session_id": SES, "console": True, "request_id": e.request_id})
    return q, e


def member_id(site, who):
    return site.app.state.access.authorize(site.token(who), WS, "station:read").member_id


def owner_token(site):
    """A sign-in of the workspace's Admin (its local owner), as ``build_site`` uses to add members."""
    from rplat.schema import Member
    from rplat.slots import Identity

    owner = next(m for m in site.plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
    return site.login._issue(Identity(subject=owner.login_subject, kind="person")).token


def base(site, sta=None):
    return f"/workspaces/{WS}/stations/{sta or site.station_id}/rescue"


def card(c, sta):
    return next(x for x in c.get(f"/workspaces/{WS}/rescue").json()["stations"] if x["station_id"] == sta)


def other_station(site, *, adapter="sim6", name="bench-1"):
    """A second station with a snapshot like sim6's, its arm driven by ``adapter``."""
    from rplat.schema import Station, StationSnapshot

    meta = site.plat.meta
    sim6 = meta.get(Station, site.station_id)
    snap = meta.get(StationSnapshot, sim6.current_snapshot_id)
    s = meta.put(Station(workspace_id=WS, name=name))
    d = snap.model_dump()
    d.pop("id"), d.pop("digest")
    d["devices"] = [{**dev, "adapter": adapter} if dev["kind"] == "arm" else dev for dev in d["devices"]]
    new = meta.put(StationSnapshot.model_validate({**d, "station_id": s.id}))
    return meta.update(Station, s.id, current_snapshot_id=new.id)


# ---------------------------------------------------------------- pages render


def test_the_console_station_screen_and_failures_render_with_the_request(fresh_site):
    q, e = seed(fresh_site)
    c = fresh_site.client("op")
    sid = fresh_site.station_id
    for path, needles in {
        f"/web/workspaces/{WS}/rescue": [
            "Rescue",
            "1 waiting",
            "sim6",
            "stuck: no joint moved",
            "Claim sim6",
            e.request_id[:9],
        ],
        f"/web/workspaces/{WS}/rescue?part=board": ["data-changed-ns", "Claim sim6"],
        f"/web/workspaces/{WS}/stations/{sid}/rescue": ["sim6", "Claim sim6", "The policy drives"],
        f"/web/workspaces/{WS}/stations/{sid}/rescue?part=panel": ["data-changed-ns"],
        f"/web/workspaces/{WS}/failures": ["Failures"],
    }.items():
        r = c.get(path, headers=HTML)
        assert r.status_code == 200, (path, r.text[:400])
        assert r.headers["cache-control"] == "no-store"
        for n in needles:
            assert n in r.text, (path, n)
    assert "<html" not in c.get(f"/web/workspaces/{WS}/rescue?part=board", headers=HTML).text  # only the live part
    got = c.get(f"/workspaces/{WS}/rescue").json()
    (one,) = [x for x in got["stations"] if x["request"]]
    assert one["request"]["request_id"] == e.request_id and one["can"]["claim"] and not one["can"]["takeover"]
    assert got["waiting"] == 1 and got["problems"] == []


def test_waiting_stations_come_first_most_urgent_first(fresh_site):
    q = queue(fresh_site)
    a = other_station(fresh_site, name="a-quiet")
    b = other_station(fresh_site, name="b-line")
    q.request(fresh_site.station_id, station="sim6", rung="operator_rescue", cause="stuck", monitor="stuck")
    q.request(b.id, station="b-line", rung="line_stop", cause="line", monitor="failing")
    names = [x["station"] for x in fresh_site.client("op").get(f"/workspaces/{WS}/rescue").json()["stations"]]
    assert names.index("b-line") < names.index("sim6") < names.index(a.name)


# ---------------------------------------------------------------- a rescue through the forms


def test_claim_takeover_handback_and_resolve_through_the_forms(fresh_site):
    q, e = seed(fresh_site)
    c = fresh_site.client("op")
    sid = fresh_site.station_id
    me = member_id(fresh_site, "op")
    web = f"/web{base(fresh_site)}"

    r = c.post(f"{web}/claim", data={"request_id": e.request_id}, headers=POST, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].endswith("/rescue?done=claim")
    assert q.look(sid).open.claimed_by == me
    page = c.get(r.headers["location"], headers=HTML).text
    assert "Claimed. You have it." in page and "Take over" in page and "Label and resolve" in page

    r = c.post(f"{web}/takeover", data={"request_id": e.request_id}, headers=POST, follow_redirects=False)
    assert r.status_code == 303
    (a,) = q.look(sid).asks
    assert (a["what"], a["by"], a["request_id"]) == ("takeover", me, e.request_id)
    now = card(c, sid)
    assert not now["can"]["takeover"] and now["can"]["handback"]  # asked: pending until the run reports

    q.report(sid, {"state": "correcting", "session_id": SES, "console": True, "request_id": e.request_id})
    assert "You have the arm" in c.get(f"/web/workspaces/{WS}/stations/{sid}/rescue?part=panel", headers=HTML).text

    r = c.post(f"{web}/handback", data={"request_id": e.request_id}, headers=POST, follow_redirects=False)
    assert r.status_code == 303 and [x["what"] for x in q.look(sid).asks] == ["takeover", "handback"]
    q.report(sid, {"state": "autonomous", "session_id": SES, "console": True, "request_id": e.request_id})
    assert card(c, sid)["can"]["takeover"]  # the arm is back with the policy: it may be taken again

    r = c.post(
        f"{web}/resolve",
        data={"request_id": e.request_id, "label": "stuck", "note": "freed the wrist"},
        headers=POST,
        follow_redirects=False,
    )
    assert r.status_code == 303
    look = q.look(sid)
    assert look.open is None and look.history[0]["how"] == "stuck: freed the wrist"
    assert look.history[0]["resolved_by"] == me
    page = c.get(f"/web/workspaces/{WS}/rescue", headers=HTML).text
    assert "stuck: freed the wrist" in page and "0 waiting" in page


def test_the_api_does_the_same_steps_and_answers_json(fresh_site):
    q, e = seed(fresh_site)
    c = fresh_site.client("op")
    b = base(fresh_site)
    assert c.post(f"{b}/claim", json={"request_id": e.request_id}, headers=SAME).json()["state"] == "claimed"
    assert c.post(f"{b}/takeover", json={"request_id": e.request_id}, headers=SAME).json()["what"] == "takeover"
    got = c.post(f"{b}/release", json={"request_id": e.request_id, "why": "wrong station"}, headers=SAME)
    assert got.json()["state"] == "waiting"
    assert q.look(fresh_site.station_id).asks == ()


def test_every_form_on_the_rescue_screens_posts_to_an_api_route_with_the_same_check(fresh_site):
    """The forms in every state a station passes through: waiting, claimed, taken, handed back."""
    q, e = seed(fresh_site)
    c = fresh_site.client("op")
    sid = fresh_site.station_id
    pages = [
        f"/web/workspaces/{WS}/rescue",
        f"/web/workspaces/{WS}/stations/{sid}/rescue",
        f"/web/workspaces/{WS}/failures",
    ]
    forms = set()

    def collect():
        for path in pages:
            r = c.get(path, headers=HTML)
            assert r.status_code == 200, path
            forms.update(Page(r.text).forms)
            for link in Page(r.text).links:
                if link.startswith("/web/workspaces/"):
                    assert c.get(link, headers=HTML).status_code == 200, link

    collect()
    c.post(f"{base(fresh_site)}/claim", json={"request_id": e.request_id}, headers=SAME)
    collect()
    c.post(f"{base(fresh_site)}/takeover", json={"request_id": e.request_id}, headers=SAME)
    q.report(sid, {"state": "correcting", "session_id": SES, "console": True, "request_id": e.request_id})
    collect()
    acts = {a.rsplit("/", 1)[-1] for m, a in forms if m == "POST" and "/rescue/" in a}
    assert acts == {"claim", "takeover", "handback", "resolve", "release"}, acts
    for method, action in sorted(forms):
        if action == "/web/logout":
            continue
        web_path, web_perms = _route_for(fresh_site.app, method, action)
        api_path, api_perms = _route_for(fresh_site.app, method, action.removeprefix("/web"))
        assert web_path is not None and api_path is not None, (method, action)
        assert api_path == web_path.removeprefix("/web") and api_perms == web_perms, (action, web_perms, api_perms)


# ---------------------------------------------------------------- every write names its request


def test_a_write_naming_a_request_that_is_no_longer_open_changes_nothing(fresh_site):
    q, e = seed(fresh_site)
    c = fresh_site.client("op")
    b = base(fresh_site)
    sid = fresh_site.station_id
    q.resolve(sid, "someone", "cleared it", request_id=e.request_id, claim=True)
    new, _ = q.request(
        sid, station="sim6", rung="operator_rescue", cause="stuck again", monitor="stuck", session_id=SES
    )
    for step, body in (
        ("claim", {}),
        ("takeover", {}),
        ("handback", {}),
        ("release", {}),
        ("resolve", {"label": "stuck"}),
    ):
        r = c.post(f"{b}/{step}", json={"request_id": e.request_id, **body}, headers=SAME)
        assert r.status_code == 409, (step, r.text)
        assert e.request_id in r.json()["detail"] and new.request_id in r.json()["detail"], (step, r.json())
    look = q.look(sid)
    assert look.open.request_id == new.request_id and look.open.state == "waiting" and look.asks == ()
    # the form says why, on the screen, with the same status
    r = c.post(f"/web{b}/claim", data={"request_id": e.request_id}, headers=POST)
    assert r.status_code == 409 and "is closed" in r.text


@pytest.mark.parametrize("body", [{}, {"request_id": ""}, {"request_id": "   "}])
def test_a_write_naming_no_request_is_refused(fresh_site, body):
    q, e = seed(fresh_site)
    r = fresh_site.client("op").post(f"{base(fresh_site)}/claim", json=body, headers=SAME)
    assert r.status_code == 422
    assert q.look(fresh_site.station_id).open.state == "waiting"


@pytest.mark.parametrize("label", ["", "jammed", None])
def test_a_resolve_needs_one_of_the_failure_labels(fresh_site, label):
    q, e = seed(fresh_site)
    c = fresh_site.client("op")
    c.post(f"{base(fresh_site)}/claim", json={"request_id": e.request_id}, headers=SAME)
    body = {"request_id": e.request_id} if label is None else {"request_id": e.request_id, "label": label}
    r = c.post(f"{base(fresh_site)}/resolve", json=body, headers=SAME)
    assert r.status_code == 422
    assert q.look(fresh_site.station_id).open is not None


def test_the_resolve_form_picks_no_label_for_the_person_and_a_form_with_none_is_refused(fresh_site):
    """The station's monitor is a guess, not the person's label: no radio is checked, and the form posted with no
    label changes nothing."""
    import re

    q, e = seed(fresh_site)
    c = fresh_site.client("op")
    sid = fresh_site.station_id
    c.post(f"{base(fresh_site)}/claim", json={"request_id": e.request_id}, headers=SAME)
    page = c.get(f"/web/workspaces/{WS}/stations/{sid}/rescue", headers=HTML).text
    radios = re.findall(r'<input type="radio" name="label"[^>]*>', page)
    assert len(radios) > 1 and all("required" in x for x in radios)
    assert not [x for x in radios if "checked" in x], radios
    for data in ({"request_id": e.request_id}, {"request_id": e.request_id, "label": "", "note": "x"}):
        r = c.post(f"/web{base(fresh_site)}/resolve", data=data, headers=POST, follow_redirects=False)
        assert r.status_code == 422 and "Label and resolve" in r.text
        look = q.look(sid)
        assert look.open.request_id == e.request_id and look.open.state == "claimed" and look.history == ()


def test_only_the_claimant_asks_for_the_arm_or_resolves(fresh_site):
    q, e = seed(fresh_site)
    eng, op = fresh_site.client("eng"), fresh_site.client("op")
    b = base(fresh_site)
    assert eng.post(f"{b}/claim", json={"request_id": e.request_id}, headers=SAME).status_code == 200
    for step, body in (("takeover", {}), ("handback", {}), ("release", {}), ("resolve", {"label": "stuck"})):
        r = op.post(f"{b}/{step}", json={"request_id": e.request_id, **body}, headers=SAME)
        assert r.status_code == 409 and "claimed by" in r.json()["detail"], (step, r.text)
    assert op.post(f"{b}/claim", json={"request_id": e.request_id}, headers=SAME).status_code == 409
    assert not card(op, fresh_site.station_id)["can"]["claim"]


# ---------------------------------------------------------------- roles and stations


def test_an_operator_acts_only_on_stations_they_hold(fresh_site):
    bench = other_station(fresh_site)
    q, e = seed(fresh_site, sta=bench.id, name=bench.name)
    c = fresh_site.client("op")
    for step in ("claim", "takeover", "handback", "release", "resolve"):
        r = c.post(
            f"{base(fresh_site, bench.id)}/{step}", json={"request_id": e.request_id, "label": "stuck"}, headers=SAME
        )
        assert r.status_code == 403 and "do not hold station bench-1" in r.json()["detail"], (step, r.text)
    got = card(c, bench.id)
    assert not any(got["can"].values()) and "do not hold bench-1" in got["why_not"]
    page = c.get(f"/web{base(fresh_site, bench.id)}", headers=HTML).text
    assert "/rescue/claim" not in page and "only its Operators act on it" in page
    assert q.look(bench.id).open.state == "waiting"


def test_an_engineer_without_a_station_role_reads_but_never_acts(fresh_site):
    fresh_site.app.state.access.add_member(
        owner_token(fresh_site), WS, email="ana@example.com", roles=["engineer"], station_ids=[]
    )
    q, e = seed(fresh_site)
    c = fresh_site.client("ana")
    assert c.get(f"/web/workspaces/{WS}/rescue", headers=HTML).status_code == 200
    assert c.get(f"/web/workspaces/{WS}/failures", headers=HTML).status_code == 200
    r = c.post(f"{base(fresh_site)}/claim", json={"request_id": e.request_id}, headers=SAME)
    assert r.status_code == 403 and "session:start" in r.json()["detail"]
    assert "/rescue/claim" not in c.get(f"/web/workspaces/{WS}/rescue", headers=HTML).text


def test_a_non_member_gets_the_same_404_and_a_signed_out_caller_401(fresh_site):
    q, e = seed(fresh_site)
    out = fresh_site.client("out")
    for path in (f"/web/workspaces/{WS}/rescue", f"/web{base(fresh_site)}", f"/web/workspaces/{WS}/failures"):
        assert out.get(path, headers=HTML).status_code == 404, path
    assert out.post(f"{base(fresh_site)}/claim", json={"request_id": e.request_id}, headers=SAME).status_code == 404
    assert fresh_site.client().get(f"/workspaces/{WS}/rescue").status_code == 401
    me = fresh_site.app.state.access.me(fresh_site.token("op"))
    home = next(w["workspace_id"] for w in me["workspaces"] if w["home"])
    r = fresh_site.client("op").post(
        f"/workspaces/{home}/stations/{fresh_site.station_id}/rescue/claim",
        json={"request_id": e.request_id},
        headers=SAME,
    )
    assert r.status_code in (403, 404)
    assert q.look(fresh_site.station_id).open.state == "waiting"


def test_a_form_posted_from_another_site_is_refused(fresh_site):
    q, e = seed(fresh_site)
    c = fresh_site.client("op")
    r = c.post(
        f"/web{base(fresh_site)}/claim",
        data={"request_id": e.request_id},
        headers={**HTML, "origin": "https://evil.example"},
    )
    assert r.status_code == 401 and q.look(fresh_site.station_id).open.state == "waiting"


# ---------------------------------------------------------------- simulated stations only, and only a listening run


def test_a_takeover_is_never_asked_of_a_station_that_moves_a_real_arm(fresh_site, monkeypatch):
    from rplat import slots

    real = slots.adapters
    RealArm = type("RealArm", (real("robot")["sim6"],), {})  # a real adapter on a sim's code: FAKE is not inherited
    monkeypatch.setattr(
        slots, "adapters", lambda slot: {**real(slot), "so101": RealArm} if slot == "robot" else real(slot)
    )
    held = [fresh_site.station_id]
    for adapter, why in (("so101", "which moves a real arm"), ("mystery", "does not know")):
        bench = other_station(fresh_site, adapter=adapter, name=f"bench-{adapter}")
        held.append(bench.id)
        fresh_site.app.state.access.assign_stations(
            owner_token(fresh_site), WS, member_id(fresh_site, "op"), "operator", held
        )
        q, e = seed(fresh_site, sta=bench.id, name=bench.name)
        c = fresh_site.client("op")
        b = base(fresh_site, bench.id)
        assert c.post(f"{b}/claim", json={"request_id": e.request_id}, headers=SAME).status_code == 200
        r = c.post(f"{b}/takeover", json={"request_id": e.request_id}, headers=SAME)
        assert r.status_code == 409 and "simulated stations only" in r.json()["detail"] and why in r.json()["detail"]
        assert q.look(bench.id).asks == ()
        got = card(c, bench.id)
        assert not got["simulated"] and not got["can"]["takeover"] and why in got["why_not"]


@pytest.mark.parametrize(
    "report,why",
    [
        (None, "never reported"),
        ({"state": "autonomous", "session_id": SES}, "not a console run"),
        ({"state": "autonomous", "session_id": "ses_0000000000000002", "console": True}, "not the one reporting now"),
        ({"state": "ended", "session_id": SES, "console": True}, "has ended"),
    ],
)
def test_a_takeover_is_asked_only_of_a_run_listening_for_that_request(fresh_site, report, why):
    q, e = seed(fresh_site, report=False)
    sid = fresh_site.station_id
    if report is not None:
        q.report(sid, report)
    c = fresh_site.client("op")
    c.post(f"{base(fresh_site)}/claim", json={"request_id": e.request_id}, headers=SAME)
    r = c.post(f"{base(fresh_site)}/takeover", json={"request_id": e.request_id}, headers=SAME)
    assert r.status_code == 409 and why in r.json()["detail"], r.text
    assert q.look(sid).asks == () and why in card(c, sid)["why_not"]


def test_a_takeover_is_never_asked_for_a_request_that_names_no_session_or_another_request(fresh_site):
    q = queue(fresh_site)
    sid = fresh_site.station_id
    c = fresh_site.client("op")
    e, _ = q.request(sid, station="sim6", rung="operator_rescue", cause="stuck", monitor="stuck")  # no session
    q.report(sid, {"state": "autonomous", "session_id": SES, "console": True, "request_id": e.request_id})
    c.post(f"{base(fresh_site)}/claim", json={"request_id": e.request_id}, headers=SAME)
    r = c.post(f"{base(fresh_site)}/takeover", json={"request_id": e.request_id}, headers=SAME)
    assert r.status_code == 409 and "names no session" in r.json()["detail"], r.text
    q.resolve(sid, member_id(fresh_site, "op"), "stuck", request_id=e.request_id)
    e2, _ = q.request(sid, station="sim6", rung="operator_rescue", cause="stuck", monitor="stuck", session_id=SES)
    q.report(sid, {"state": "autonomous", "session_id": SES, "console": True, "request_id": e.request_id})  # stale
    c.post(f"{base(fresh_site)}/claim", json={"request_id": e2.request_id}, headers=SAME)
    r = c.post(f"{base(fresh_site)}/takeover", json={"request_id": e2.request_id}, headers=SAME)
    assert r.status_code == 409 and f"serves request {e.request_id}" in r.json()["detail"], r.text
    assert q.look(sid).asks == ()


def test_a_run_that_ends_while_the_takeover_is_written_gets_no_ask(fresh_site, monkeypatch):
    """The run's report changes between the route's first read of the row and its write: the write is retried on a
    fresh read, which sees the run has ended, and refuses."""
    from rplat.rescue.queue import RescueQueue

    q, e = seed(fresh_site)
    sid = fresh_site.station_id
    c = fresh_site.client("op")
    c.post(f"{base(fresh_site)}/claim", json={"request_id": e.request_id}, headers=SAME)
    real, done = RescueQueue._read, []

    def read(self, station_id):
        got = real(self, station_id)
        if not done:
            done.append(True)
            queue(fresh_site).report(
                sid, {"state": "ended", "session_id": SES, "console": True, "request_id": e.request_id}
            )
        return got

    monkeypatch.setattr(RescueQueue, "_read", read)
    r = c.post(f"{base(fresh_site)}/takeover", json={"request_id": e.request_id}, headers=SAME)
    monkeypatch.setattr(RescueQueue, "_read", real)
    assert done and r.status_code == 409 and "has ended" in r.json()["detail"], r.text
    assert q.look(sid).asks == ()


def test_a_station_without_a_snapshot_is_not_simulated(fresh_site):
    from rplat.api.routes.rescue import simulated
    from rplat.schema import Station

    bare = fresh_site.plat.meta.put(Station(workspace_id=WS, name="bare"))
    assert simulated(fresh_site.plat.meta, bare) == (
        False,
        "station bare has no snapshot, so nothing says it is simulated",
    )


# ---------------------------------------------------------------- a row nobody can read


def test_a_station_whose_row_cannot_be_read_is_named_and_the_others_still_listed(fresh_site):
    from rplat.schema import Event
    from rplat.schema.ids import derived_id

    bench = other_station(fresh_site)
    q, e = seed(fresh_site)
    q.request(bench.id, station="bench-1", rung="operator_rescue", cause="stuck", monitor="stuck")
    rec, v = fresh_site.plat.meta.get_versioned(Event, derived_id("ev", "rescue_queue", WS, bench.id))
    fresh_site.plat.meta.put_expecting(
        Event.model_validate({**rec.model_dump(), "data": {**rec.data, "open": {**rec.data["open"], "rung": "panic"}}}),
        v,
    )
    c = fresh_site.client("op")
    got = c.get(f"/workspaces/{WS}/rescue").json()
    assert [p["station"] for p in got["problems"]] == ["bench-1"] and "unreadable request" in got["problems"][0]["why"]
    assert [x["station"] for x in got["stations"] if x["request"]] == ["sim6"]
    page = c.get(f"/web/workspaces/{WS}/rescue", headers=HTML).text
    assert "bench-1</b> cannot be read" in page and "Claim sim6" in page
    r = c.get(f"/workspaces/{WS}/stations/{bench.id}/rescue")
    assert r.status_code == 409 and "unreadable request" in r.json()["detail"]
    fail = c.get(f"/workspaces/{WS}/failures").json()
    assert [p["station"] for p in fail["problems"]] == ["bench-1"]


# ---------------------------------------------------------------- failures


def test_the_failures_list_shows_failed_episodes_with_their_labels_and_rescue(fresh_site):
    from rplat.data.index import Index

    idx = Index(fresh_site.home / "index")
    eps = [
        e
        for e in idx.episodes()
        if e.workspace_id == WS and e.station_id == fresh_site.station_id and e.derived_from is None
    ]
    ep = eps[0]
    with idx.locked():
        idx.label_committed(ep.id, "failure_label", "stuck")
        idx.label_committed(ep.id, "label", "alert:stuck")
        idx.label_committed(ep.id, "label", "rescued")
    q = queue(fresh_site)
    e, _ = q.request(
        fresh_site.station_id, station="sim6", rung="operator_rescue", cause="stuck", monitor="stuck", episode_id=ep.id
    )
    q.resolve(fresh_site.station_id, "pat", "stuck: freed it", request_id=e.request_id, claim=True)
    c = fresh_site.client("op")
    got = c.get(f"/workspaces/{WS}/failures").json()
    row = next(r for r in got["episodes"] if r["episode_id"] == ep.id)
    assert row["failure_label"] == "stuck" and row["alerts"] == ["stuck"] and row["rescued"]
    assert row["rescue"]["how"] == "stuck: freed it" and row["station"] == "sim6"
    assert got["counts"]["stuck"] >= 1
    want = {
        x.id
        for x in idx.episodes()
        if x.workspace_id == WS
        and x.derived_from is None
        and (x.outcome == "failure" or x.failure_label is not None or "needs_review" in x.validity_flags)
    }
    assert {r["episode_id"] for r in got["episodes"]} == want
    page = c.get(f"/web/workspaces/{WS}/failures?station_id={fresh_site.station_id}", headers=HTML).text
    assert ep.id in page and "stuck: freed it" in page and "rescued" in page
    bench = other_station(fresh_site)
    assert c.get(f"/workspaces/{WS}/failures?station_id={bench.id}").json()["episodes"] == []
    assert c.get(f"/workspaces/{WS}/failures?station_id=sta_0000000000000000").status_code == 404


def test_every_station_on_the_failures_page_is_the_whole_workspace_and_a_blank_api_filter_is_refused(fresh_site):
    c = fresh_site.client("op")
    every = c.get(f"/web/workspaces/{WS}/failures?station_id=", headers=HTML)  # what the form's first choice sends
    assert every.status_code == 200
    assert every.text.count('class="card') == c.get(f"/web/workspaces/{WS}/failures", headers=HTML).text.count(
        'class="card'
    )
    for blank in ("", "%20"):
        r = c.get(f"/workspaces/{WS}/failures?station_id={blank}")
        assert r.status_code == 422 and "station_id is blank" in r.json()["detail"], r.text


# ---------------------------------------------------------------- the live part


def test_the_live_part_is_the_same_until_something_changes(fresh_site, monkeypatch):
    """The page swaps the live part only when it differs: a clock in it would swap it, and move the person's place,
    every second."""
    import rplat.api.routes.rescue as rescue

    q, e = seed(fresh_site)
    c = fresh_site.client("op")
    board = f"/web/workspaces/{WS}/rescue?part=board"
    first = c.get(board, headers=HTML).text
    real = rescue.time.time_ns
    monkeypatch.setattr(rescue.time, "time_ns", lambda: real() + 3_600_000_000_000)  # an hour on
    assert c.get(board, headers=HTML).text == first
    c.post(f"{base(fresh_site)}/claim", json={"request_id": e.request_id}, headers=SAME)
    assert c.get(board, headers=HTML).text != first


def test_the_not_updating_note_stays_hidden_until_the_server_stops_answering(fresh_site):
    """A pill sets its own display, which beats the hidden attribute unless the page says otherwise."""
    page = fresh_site.client("op").get(f"/web/workspaces/{WS}/rescue", headers=HTML).text
    assert 'id="stale" class="pill bad" hidden' in page
    assert "[hidden] { display: none !important; }" in page
