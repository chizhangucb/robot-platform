"""A14: every screen renders from a seeded store with its real records, every link on a page opens, and every form
on a page has an API route that does the same thing with the same check (the walk follows every link and form)."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from rplat.api import auth
from web_kit import HTML, ORIGIN, WS


class Page(HTMLParser):
    def __init__(self, text: str):
        super().__init__()
        self.links: list[str] = []
        self.forms: list[tuple[str, str]] = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])
        if tag == "form":
            self.forms.append(((a.get("method") or "get").upper(), a.get("action") or ""))


def crawl(c, start: str = "/web") -> dict[str, tuple[int, str]]:
    """Every page reachable from ``start`` by links within the web app: path -> (status, html)."""
    seen: dict[str, tuple[int, str]] = {}
    todo = [start]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        r = c.get(path, headers=HTML)
        seen[path] = (r.status_code, r.text)
        if r.status_code == 200 and r.headers["content-type"].startswith("text/html"):
            todo += [h for h in Page(r.text).links if h.startswith("/web") and h not in seen]
    return seen


def _template(path: str) -> str:
    return re.sub(r"/(ws|sta|rnd|cmp|ck|ses|ds|snap|tp|pro|ep|job|rcp|cost|task|tr|ev)_[0-9a-z]+", r"/{\1}", path)


def _route_for(app, method: str, path: str):
    """The app route that serves ``method path``, with its declared permissions."""
    from starlette.routing import Match

    scope = {"type": "http", "method": method, "path": path, "root_path": "", "query_string": b"", "headers": []}
    for full, route, perms in auth.walk_routes(app.routes):
        if route.matches(scope)[0] == Match.FULL:
            return full, perms
    return None, None


# ---------------------------------------------------------------- each page renders from the seeded store


def test_each_screen_renders_with_the_rounds_real_records(site):
    from rplat.schema import Comparison, Round

    c = site.client("eng")
    rnd = next(r for r in site.plat.meta.find(Round) if r.workspace_id == WS)
    cmp_ = site.plat.meta.get(Comparison, rnd.comparison_id)
    sid = site.station_id
    pages = {
        "/web": ["local workspace", WS],
        f"/web/workspaces/{WS}/stations": ["sim6", sid],
        f"/web/workspaces/{WS}/stations/{sid}": ["Promotion history", "Devices", rnd.id],
        f"/web/workspaces/{WS}/stations/{sid}/sessions": ["Coverage map", "Collect sessions"],
        f"/web/workspaces/{WS}/rounds": [rnd.id[:10], f"round {rnd.index}"],
        f"/web/workspaces/{WS}/rounds/{rnd.id}": [rnd.id, "compare.p_candidate", cmp_.id],
        f"/web/workspaces/{WS}/comparisons": [cmp_.id],
        f"/web/workspaces/{WS}/comparisons/{cmp_.id}": [cmp_.id, f"{cmp_.p_candidate:.0%}", cmp_.plan_id[:9]],
        f"/web/workspaces/{WS}/lineage/{cmp_.id}": [cmp_.plan_id, cmp_.candidate_id],
    }
    for path, needles in pages.items():
        r = c.get(path, headers=HTML)
        assert r.status_code == 200, (path, r.text[:500])
        assert r.headers["cache-control"] == "no-store"
        for n in needles:
            assert n in r.text, (path, n)


def test_the_round_screen_shows_the_numbers_the_round_reported_each_with_its_record(site):
    from rplat.schema import Comparison, Round

    c = site.client("eng")
    rnd = next(r for r in site.plat.meta.find(Round) if r.workspace_id == WS)
    got = c.get(f"/workspaces/{WS}/rounds/{rnd.id}").json()
    assert got["state"] in ("done", "stopped") and [s["name"] for s in got["steps"]][:3] == [
        "baseline",
        "collect",
        "gate",
    ]
    nums = {n["name"]: n for n in got["numbers"]}
    cmp_ = site.plat.meta.get(Comparison, rnd.comparison_id)
    assert nums["compare.p_candidate"] == {
        "name": "compare.p_candidate",
        "value": cmp_.p_candidate,
        "source_id": cmp_.id,
    }
    assert nums["revision.episodes"]["source_id"] == rnd.dataset_revision_id
    assert nums["gate.passed"]["value"] + nums["gate.refused"]["value"] == nums["collect.episodes"]["value"]
    # every number's record opens its lineage on the web
    for n in got["numbers"]:
        assert c.get(f"/web/workspaces/{WS}/lineage/{n['source_id']}", headers=HTML).status_code == 200


def test_the_coverage_map_counts_every_finished_collected_episode_once(site):
    """From the session index, as ``rplat collect`` maps it: every finished episode of the station's collect
    sessions, once; trial episodes and derived copies never."""
    from rplat.data.index import Index

    c = site.client("eng")
    view = c.get(f"/workspaces/{WS}/stations/{site.station_id}/sessions").json()
    idx = Index(site.home / "index")
    teleop = {s.id for s in idx.sessions() if s.station_id == site.station_id and s.mode == "teleop"}
    finished = [
        e for e in idx.episodes() if e.session_id in teleop and e.derived_from is None and e.end_reason == "finished"
    ]
    cov = view["coverage"]
    assert cov["episodes"] == len(finished) == view["finished"] > 0
    assert sum(cell["count"] for row in cov["rows"] for cell in row) + cov["outside"] + cov["unplaced"] == len(finished)
    assert view["successes"] == sum(1 for e in finished if e.outcome == "success")
    assert {s["id"] for s in view["sessions"]} == teleop
    trial_sessions = {s.id for s in idx.sessions() if s.station_id == site.station_id and s.mode != "teleop"}
    assert trial_sessions and not trial_sessions & {s["id"] for s in view["sessions"]}


def test_the_compare_screen_pairs_every_stored_trial(site):
    from rplat.schema import Comparison, Trial

    c = site.client("eng")
    cmp_ = next(x for x in site.plat.meta.find(Comparison) if x.workspace_id == WS)
    got = c.get(f"/workspaces/{WS}/comparisons/{cmp_.id}").json()
    trials = {t.id for t in site.plat.meta.find(Trial, plan_id=cmp_.plan_id)}
    shown = {p[side]["trial_id"] for p in got["pairs"] for side in ("baseline", "candidate") if p.get(side)}
    assert shown == trials and len(got["pairs"]) * 2 == len(trials)
    assert (got["ci_low"], got["ci_high"]) == tuple(cmp_.ci_diff)
    # its standing now, next to the decision (C09): a real round's trials hold the simulator's own outcome
    assert got["standing"]["counts"] is True, got["standing"]
    assert "the simulator's own outcome as the index records it" in got["standing"]["reason"]
    assert 0 <= got["bar"]["low"] <= got["bar"]["point"] <= got["bar"]["low"] + got["bar"]["width"] <= 100


# ---------------------------------------------------------------- every link opens, every form has an API route


def test_every_link_on_every_page_opens(site):
    pages = crawl(site.client("eng"))
    bad = {p: s for p, (s, _) in pages.items() if s != 200}
    assert not bad, bad
    kinds = {_template(p.split("?")[0]) for p in pages}
    assert {
        "/web",
        "/web/workspaces/{ws}/stations",
        "/web/workspaces/{ws}/stations/{sta}",
        "/web/workspaces/{ws}/stations/{sta}/sessions",
        "/web/workspaces/{ws}/rounds",
        "/web/workspaces/{ws}/rounds/{rnd}",
        "/web/workspaces/{ws}/comparisons",
        "/web/workspaces/{ws}/comparisons/{cmp}",
        "/web/workspaces/{ws}/lineage/{cmp}",
        "/web/workspaces/{ws}/lineage/{ck}",
    } <= kinds
    assert len(pages) > 20


def test_every_form_on_every_page_has_an_api_route_with_the_same_check(site):
    """Each form posts to ``/web`` + the path of the API route doing the same thing, with the same method, and the
    page route and the API route declare the same permission. The sign-in forms are the login itself (public)."""
    c = site.client("eng")
    pages = crawl(c)
    pages["/web/login"] = (200, c.get("/web/login").text)
    forms = {f for _, (s, text) in pages.items() if s == 200 for f in Page(text).forms}
    assert ("POST", "/web/logout") in forms and ("POST", "/web/login") in forms
    actions = 0
    for method, action in sorted(forms):
        web_path, web_perms = _route_for(site.app, method, action)
        assert web_path is not None, (method, action)
        if action in ("/web/login", "/web/login/code", "/web/login/link", "/web/logout"):
            assert web_perms == []  # the public sign-in pages: rplat login and logout
            continue
        api = action.removeprefix("/web")
        api_path, api_perms = _route_for(site.app, method, api)
        assert api_path is not None, f"form {method} {action} has no API route {method} {api}"
        assert api_path == web_path.removeprefix("/web") and api_perms == web_perms, (action, web_perms, api_perms)
        actions += 1
    assert actions >= 1  # collect


def test_every_screen_route_has_an_api_route_with_the_same_check(site):
    from rplat.api import web

    walked = auth.walk_routes(site.app.routes)
    api = {(p, m): perms for p, r, perms in walked for m in getattr(r, "methods", ())}
    screens = [(p, r, perms) for p, r, perms in walked if p.startswith(f"{web.PREFIX}/workspaces/")]
    assert len(screens) >= 8
    for path, route, perms in screens:
        for m in route.methods:
            assert api.get((path.removeprefix(web.PREFIX), m)) == perms, (m, path, perms)


# ---------------------------------------------------------------- roles on the screens


def test_an_operator_sees_stations_and_collect_but_no_data_screens_and_no_collect_form(site):
    c = site.client("op")
    sid = site.station_id
    r = c.get(f"/web/workspaces/{WS}/stations/{sid}/sessions", headers=HTML)
    assert r.status_code == 200 and "Coverage map" in r.text
    assert ("POST", f"/web/workspaces/{WS}/stations/{sid}/sessions") not in Page(r.text).forms
    assert "/rounds" not in r.text and "/lineage/" not in r.text  # no link it could not open
    for path in (
        f"/web/workspaces/{WS}/rounds",
        f"/web/workspaces/{WS}/comparisons",
        f"/web/workspaces/{WS}/lineage/{sid}",
    ):
        assert c.get(path, headers=HTML).status_code == 403, path
    got = c.post(
        f"/web/workspaces/{WS}/stations/{sid}/sessions", data={"episodes": "1"}, headers={**HTML, "origin": ORIGIN}
    )
    assert got.status_code == 403
    pages = crawl(c)
    assert {s for s, _ in pages.values()} == {200}, {p: s for p, (s, _) in pages.items() if s != 200}


def test_a_non_member_gets_the_same_404_for_every_screen(site):
    from rplat.schema import Round

    c = site.client("out")
    rnd = next(r for r in site.plat.meta.find(Round) if r.workspace_id == WS)
    for path in (
        f"/web/workspaces/{WS}/stations",
        f"/web/workspaces/{WS}/rounds/{rnd.id}",
        f"/web/workspaces/{WS}/lineage/{rnd.id}",
    ):
        got = c.get(path, headers=HTML)
        assert got.status_code == 404 and got.json() == {"detail": f"workspace {WS} not found"}, path


def test_a_record_of_another_workspace_is_the_same_404_as_none(site):
    """Ids reach only the caller's workspace: a record that exists elsewhere reads as not found."""
    from rplat.schema import Round

    c = site.client("eng")
    rnd = next(r for r in site.plat.meta.find(Round) if r.workspace_id == WS)
    me = site.app.state.access.me(site.token("eng"))
    home = next(w["workspace_id"] for w in me["workspaces"] if w["home"])
    for path in (
        f"/workspaces/{home}/rounds/{rnd.id}",
        f"/workspaces/{home}/lineage/{rnd.id}",
        f"/workspaces/{home}/stations/{site.station_id}",
        f"/workspaces/{home}/comparisons/{rnd.comparison_id}",
    ):
        got = c.get(path)
        assert got.status_code == 404, (path, got.status_code)
    assert c.get(f"/workspaces/{WS}/rounds/rnd_0000000000000000").status_code == 404
    assert c.get(f"/workspaces/{WS}/lineage/not-an-id").status_code == 404


def test_a_stopped_round_and_an_empty_station_render_honestly(fresh_site):
    """A round that stopped part way shows where and why, and claims no comparison or promotion; a station with
    nothing enrolled or collected renders as such."""
    from rplat.improve.round import STEP_EVENT, STOP_EVENT
    from rplat.schema import Event, Round, Station, Task

    meta = fresh_site.plat.meta
    bench = meta.put(Station(workspace_id=WS, name="bench-1"))
    task = next(t for t in meta.find(Task) if t.workspace_id == WS)
    rnd = meta.put(
        Round(
            workspace_id=WS,
            task_id=task.id,
            station_id=bench.id,
            index=0,
            rung="bc",
            state="stopped",
            decision="pause",
            decision_reason="stopped at gate: every episode refused",
        )
    )
    meta.put(
        Event(workspace_id=WS, station_id=bench.id, type=STEP_EVENT, data={"round_id": rnd.id, "step": "baseline"})
    )
    meta.put(
        Event(
            workspace_id=WS,
            station_id=bench.id,
            type=STOP_EVENT,
            severity="warn",
            data={"round_id": rnd.id, "step": "gate", "reason": "RuntimeError: every episode refused"},
        )
    )
    c = fresh_site.client("eng")
    got = c.get(f"/workspaces/{WS}/rounds/{rnd.id}").json()
    assert got["outcome"] == "stopped" and got["stopped_at"] == "gate" and got["comparison"] is None
    states = {s["name"]: s["state"] for s in got["steps"]}
    assert states["baseline"] == "done" and states["gate"] == "stopped" and states["promote"] == "not reached"
    page = c.get(f"/web/workspaces/{WS}/rounds/{rnd.id}", headers=HTML)
    assert page.status_code == 200 and "every episode refused" in page.text and "promoted" not in page.text
    for path in (
        f"/web/workspaces/{WS}/stations/{bench.id}",
        f"/web/workspaces/{WS}/stations",
        f"/web/workspaces/{WS}/rounds",
    ):
        r = c.get(path, headers=HTML)
        assert r.status_code == 200, (path, r.text[:300])
    station = c.get(f"/workspaces/{WS}/stations/{bench.id}").json()
    assert station["snapshot"] is None and station["default"]["checkpoint_id"] is None
