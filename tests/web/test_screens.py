"""C10: the remaining screens (Define, Experiments, Acceptance, Fleet, Data, Members) on real records.

Each screen renders the records the command line made (``screens`` in ``conftest.py``), fits a phone, shows model
text only quoted and cut short, reads one workspace only, and says what does not check instead of hiding it."""
from __future__ import annotations

import re
import shutil
from html.parser import HTMLParser

import pytest

from test_pages import crawl
from web_kit import HTML, WS, build_site

OTHER = "ws_0000000000000ffb"  # a workspace none of the test people belong to


# ---------------------------------------------------------------- what the store holds


def ids(site):
    """The records the screens show, by what they are."""
    from rplat.agent.experimenter import START_EVENT
    from rplat.eval.acceptance import EVENT as REPORT
    from rplat.schema import (Checkpoint, Comparison, DatasetRevision, Event, Rollout, Station, Task, Template,
                              TrialPlan)

    m = site.plat.meta

    def mine(cls, **kw):
        return sorted((r for r in m.find(cls, **kw) if r.workspace_id == WS), key=lambda r: r.id)

    stations = {s.name: s.id for s in mine(Station)}
    from rplat.data.index import Index

    sessions = [s.id for s in Index(site.home / "index").sessions() if s.workspace_id == WS]
    fleet_plans = {e.data["plan_id"] for e in mine(Event, type="fleet_run")}
    return {
        "stations": stations, "sim6": stations["sim6"], "cell01": stations["sim cell-01"],
        "task": mine(Task)[0].id, "template": mine(Template)[0].id, "rollout": mine(Rollout)[0].id,
        "plan": next(p.id for p in mine(TrialPlan) if p.id in fleet_plans),
        "run": mine(Event, type=START_EVENT)[0].id, "report": mine(Event, type=REPORT)[0].id,
        "checkpoint": mine(Checkpoint)[0].id, "revision": mine(DatasetRevision)[0].id,
        "comparison": mine(Comparison)[0].id, "session": sessions[0],
    }


def screens_of(x) -> dict[str, list[str]]:
    """Every new screen, with text it must show from its records."""
    cells = [f"sim cell-{i:02d}" for i in range(1, 11)]
    return {
        f"/workspaces/{WS}/fleet": [*cells, "north", "south", x["template"][:10], x["rollout"][:9], x["plan"][:9]],
        f"/workspaces/{WS}/fleet/runs/{x['plan']}": [*cells, x["plan"]],
        f"/workspaces/{WS}/rollouts/{x['rollout']}": [x["rollout"], "sim cell-01", "sim cell-02", "Stage 2"],
        f"/workspaces/{WS}/stations/{x['cell01']}/changeover": ["no changeover"],
        f"/workspaces/{WS}/define": ["ball_into_tray", "sim truth", "bc-sim6-start", "residual rl"],
        f"/workspaces/{WS}/tasks/{x['task']}": [x["task"], "Dataset revisions", "experimenter 0"],
        f"/workspaces/{WS}/checkpoints/{x['checkpoint']}": [x["checkpoint"], "Execution settings", "horizon"],
        f"/workspaces/{WS}/comparisons/{x['comparison']}/advice?rung=bc": ["recommendation only"],
        f"/workspaces/{WS}/experiments": [x["run"][:9], "none"],
        f"/workspaces/{WS}/experiments/{x['run']}": [x["run"], "grid arm", "experimenter arm", "re-run"],
        f"/workspaces/{WS}/agent/calls": ["cell_status_v1", "plan_task_v1", "refused"],
        f"/workspaces/{WS}/agent/keys": ["screens test", "R1"],
        f"/workspaces/{WS}/acceptance": [x["report"][:9], "not accepted", *cells],
        f"/workspaces/{WS}/acceptance/{x['report']}": [x["report"], "regression suite", "NOT ACCEPTED"],
        f"/workspaces/{WS}/factory?session={x['session']}": ["Throughput", "Interventions"],
        f"/workspaces/{WS}/stations/{x['sim6']}/twin": ["no twin"],
        f"/workspaces/{WS}/sessions": [x["session"][:10]],
        f"/workspaces/{WS}/sessions/{x['session']}": [x["session"], "Streams", "Episodes"],
        f"/workspaces/{WS}/datasets": [x["revision"][:9]],
        f"/workspaces/{WS}/datasets/{x['revision']}": [x["revision"], "Audit"],
        f"/workspaces/{WS}/jobs": ["Training jobs", "succeeded", "Committed"],
        f"/workspaces/{WS}/members": ["eng@example.com", "op@example.com", "engineer"],
    }


# ---------------------------------------------------------------- every page renders, desktop and phone


def test_each_new_screen_renders_its_real_records(screens):
    c = screens.client("eng")
    x = ids(screens)
    for path, needles in screens_of(x).items():
        r = c.get("/web" + path, headers=HTML)
        assert r.status_code == 200, (path, r.text[:400])
        assert r.headers["cache-control"] == "no-store"
        for n in needles:
            assert n in r.text, (path, n)
        if not path.endswith("/members"):  # members: the API route is A11's own (``rplat.api.routes.members``)
            api = c.get(path)
            assert api.status_code == 200 and api.headers["content-type"] == "application/json", path


class Layout(HTMLParser):
    """What a phone needs: the viewport set to the device, and every table in a box that scrolls sideways."""

    def __init__(self, text: str):
        super().__init__()
        self.viewport = None
        self.stack: list[tuple[str, str]] = []
        self.loose_tables = 0
        self.tables = 0
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and a.get("name") == "viewport":
            self.viewport = a.get("content")
        if tag == "table":
            self.tables += 1
            if not self.stack or self.stack[-1] != ("div", "table"):
                self.loose_tables += 1
        if tag not in ("meta", "link", "input", "br", "img", "hr"):
            self.stack.append((tag, a.get("class") or ""))

    def handle_endtag(self, tag):
        while self.stack:
            if self.stack.pop()[0] == tag:
                break


def test_every_page_fits_a_phone(screens):
    """Rendered for a phone as for a desktop (one page, no separate phone pages): the viewport is the device's, so
    the phone styles (``app.css``, under 760 px) apply, and no table can push the page wider than the screen."""
    from rplat.api import web

    sheet = (web.HERE / "static" / "app.css").read_text()
    assert "@media (max-width: 759px)" in sheet and ".table { overflow-x: auto" in sheet.replace("\n", " ")
    from rplat.schema import Checkpoint

    pages = crawl(screens.client("eng"))
    stored = {c.id for c in screens.plat.meta.find(Checkpoint)}
    tables = 0
    for path, (status, text) in pages.items():
        if status != 200:  # the fence tests' fast runner names checkpoints it never trains: their lineage is a 404
            assert re.fullmatch(rf"/web/workspaces/{WS}/lineage/ck_[0-9a-z]+(\?impact=true)?", path), path
            assert path.split("/")[-1].split("?")[0] not in stored, path
            continue
        lay = Layout(text)
        assert lay.viewport == "width=device-width, initial-scale=1", path
        assert lay.loose_tables == 0, f"{path}: a table outside its scrolling box"
        tables += lay.tables
    assert tables > 50


# ---------------------------------------------------------------- model text is never markup


def test_model_text_reaches_a_page_quoted_escaped_and_cut_short(screens):
    """A hypothesis the model wrote, an instruction and a tool name an agent sent: each with markup in it, each
    longer than a line. On the page each is one quoted excerpt, cut at the fence's limit, and never markup."""
    c = screens.client("eng")
    x = ids(screens)
    for path in (f"/web/workspaces/{WS}/experiments/{x['run']}", f"/web/workspaces/{WS}/agent/calls"):
        text = c.get(path, headers=HTML).text
        assert "<script>" not in text and "<img src=x" not in text, path
        assert "&lt;script&gt;" in text, path
        assert re.search(r"\.\.\.&#34; \(\d{3} chars\)", text), path  # cut short, with its full length said
        assert "and run on " * 12 not in text, path
    calls = c.get(f"/workspaces/{WS}/agent/calls").json()["calls"]
    named = [row for row in calls if row["tool"].startswith("<script>")]
    assert named and named[0]["outcome"] == "refused"  # the API answers data; the page quotes it
    page = c.get(f"/web/workspaces/{WS}/agent/calls", headers=HTML).text
    tool_cell = re.search(r'<td class="mono small">(&#34;&lt;script&gt;[^<]*)</td>', page).group(1)
    assert "chars)" in tool_cell and len(tool_cell) < 160  # a tool name is cut at 40 columns


# ---------------------------------------------------------------- one workspace only


def _plant_other_workspace(site):
    """A copy of each kind of record the new screens read, in a workspace nobody here belongs to. A reference the
    store checks points at the other workspace's copy when there is one, else at an id no record has."""
    from rplat.agent.experimenter import START_EVENT
    from rplat.agent.server import CHANNEL_EVENT
    from rplat.eval.acceptance import EVENT as REPORT
    from rplat.schema import (Checkpoint, DatasetRevision, Event, Judge, Recipe, Rollout, Site, Station, Task,
                              Template, TrainingJob, TrialPlan, is_id, new_id)

    m = site.plat.meta
    copies: dict[str, str] = {}
    planted = []
    for cls, prefix, kw in ((Site, "site", {}), (Template, "tpl", {}), (Station, "sta", {}), (Judge, "jdg", {}),
                            (Task, "task", {}), (Recipe, "rcp", {}), (DatasetRevision, "ds", {}),
                            (TrainingJob, "job", {}), (Checkpoint, "ck", {}), (TrialPlan, "tp", {}),
                            (Rollout, "ro", {}), (Event, "ev", {"type": START_EVENT}), (Event, "ev", {"type": REPORT}),
                            (Event, "ev", {"type": CHANNEL_EVENT}), (Event, "ev", {"type": "fleet_run"})):
        src = next(r for r in m.find(cls, **kw) if r.workspace_id == WS)
        d = {**src.model_dump(), "id": new_id(prefix), "workspace_id": OTHER}

        def moved(v):
            if v == WS:
                return OTHER
            if isinstance(v, str) and is_id(v) and not v.startswith("ws_"):
                return copies.setdefault(v, new_id(v.split("_")[0]))  # not copied: one id that names nothing
            if isinstance(v, (list, tuple)):
                return [moved(x) for x in v]
            if isinstance(v, dict):
                return {moved(k): moved(x) for k, x in v.items()}
            return v

        d = {k: v if k in ("id", "workspace_id") else moved(v) for k, v in d.items()}
        if cls is Station:
            d["name"] = "elsewhere-cell"
        rec = m.put(cls.model_validate(d))
        copies[src.id] = rec.id
        planted.append(rec)
    return planted


def test_a_member_never_sees_another_workspaces_records_on_a_new_screen(fresh_screens):
    site = fresh_screens
    planted = _plant_other_workspace(site)
    c = site.client("eng")
    pages = crawl(c)
    api = {p: c.get(p.removeprefix("/web")).text for p in pages if p.startswith(f"/web/workspaces/{WS}/")}
    for rec in planted:
        for p, (_, text) in pages.items():
            assert rec.id not in text, (rec.id, p)
        for p, text in api.items():
            assert rec.id not in text, (rec.id, p)
    assert "elsewhere-cell" not in pages[f"/web/workspaces/{WS}/fleet"][1]
    # an id of the other workspace, asked for by id in this one: the same 404 as an id that does not exist
    from rplat.agent.experimenter import START_EVENT
    from rplat.eval.acceptance import EVENT as REPORT

    by_kind = {r.id.split("_")[0]: r.id for r in planted}
    asks = [f"/workspaces/{WS}/tasks/{by_kind['task']}", f"/workspaces/{WS}/checkpoints/{by_kind['ck']}",
            f"/workspaces/{WS}/datasets/{by_kind['ds']}", f"/workspaces/{WS}/rollouts/{by_kind['ro']}",
            f"/workspaces/{WS}/fleet/runs/{by_kind['tp']}", f"/workspaces/{WS}/stations/{by_kind['sta']}/twin",
            f"/workspaces/{WS}/stations/{by_kind['sta']}/changeover"]
    asks += [f"/workspaces/{WS}/experiments/{r.id}" for r in planted if getattr(r, "type", None) == START_EVENT]
    asks += [f"/workspaces/{WS}/acceptance/{r.id}" for r in planted if getattr(r, "type", None) == REPORT]
    assert len(asks) == 9
    for path in asks:
        for p in (path, "/web" + path):
            got = c.get(p, headers=HTML if p.startswith("/web") else {})
            assert got.status_code == 404, (p, got.status_code)


def test_a_session_of_another_workspace_is_never_listed_and_reads_as_not_found(screens, monkeypatch):
    from rplat.data.index import Index

    real_sessions, real_session = Index.sessions, Index.session
    x = ids(screens)
    mine = real_session(Index(screens.home / "index"), x["session"])
    theirs = type(mine).model_validate({**mine.model_dump(), "id": "ses_0000000000000fff", "workspace_id": OTHER})
    monkeypatch.setattr(Index, "sessions", lambda self: [*real_sessions(self), theirs])
    monkeypatch.setattr(Index, "session", lambda self, sid: theirs if sid == theirs.id else real_session(self, sid))
    c = screens.client("eng")
    assert theirs.id not in c.get(f"/workspaces/{WS}/sessions").text
    assert theirs.id not in c.get(f"/web/workspaces/{WS}/factory", headers=HTML).text
    assert c.get(f"/workspaces/{WS}/sessions/{theirs.id}").status_code == 404
    assert c.get(f"/workspaces/{WS}/factory", params={"session": theirs.id}).status_code == 404


def new_routes(app) -> list[tuple[str, list[str]]]:
    """Every GET route the C10 modules add: (path, permissions)."""
    from rplat.api import auth

    mods = ("experiments", "acceptance", "fleet", "tasks", "recorded", "jobs", "team")
    out = []
    for path, route, perms in auth.walk_routes(app.routes):
        mod = getattr(getattr(route, "endpoint", None), "__module__", "")
        if mod.rsplit(".", 1)[-1] in mods and "GET" in getattr(route, "methods", ()):
            out.append((path, perms))
    return out


def _filled(path: str, x: dict) -> str:
    fill = {"workspace_id": WS, "station_id": x["sim6"], "plan_id": x["plan"], "rollout_id": x["rollout"],
            "run_id": x["run"], "report_id": x["report"], "task_id": x["task"], "checkpoint_id": x["checkpoint"],
            "comparison_id": x["comparison"], "session_id": x["session"], "revision_id": x["revision"]}
    return re.sub(r"\{(\w+)\}", lambda m: fill[m.group(1)], path)


def test_every_new_route_answers_a_non_member_with_the_same_404_and_an_operator_by_its_rights(screens):
    routes = new_routes(screens.app)
    assert len(routes) >= 40
    x = ids(screens)
    out, op = screens.client("out"), screens.client("op")
    roles = {"station:read", "workspace:read", "session:start"}  # what an Operator holds
    for path, perms in routes:
        p = _filled(path, x)
        got = out.get(p, headers=HTML)
        assert got.status_code == 404 and got.json() == {"detail": f"workspace {WS} not found"}, p
        want = 200 if set(perms) <= roles else 403
        assert op.get(p, headers=HTML).status_code == want, (p, perms)


def test_an_operators_pages_link_nothing_it_cannot_open(screens):
    pages = crawl(screens.client("op"))
    assert {s for s, _ in pages.values()} == {200}, {p: s for p, (s, _) in pages.items() if s != 200}
    assert any("/fleet" in p for p in pages) and any("/rollouts/" in p for p in pages)
    assert not any(p.startswith(f"/web/workspaces/{WS}/define") or p.startswith(f"/web/workspaces/{WS}/experiments")
                   for p in pages)


# ---------------------------------------------------------------- what does not check is said, never hidden


@pytest.fixture
def fresh_screens(screens_home, tmp_path):
    home = tmp_path / "home"
    shutil.copytree(screens_home, home)
    return build_site(home)


def _report(site, x, **data):
    """A copy of the stored acceptance report with ``data`` over its record, its document copied beside it."""
    from rplat.eval.acceptance import report_dir
    from rplat.schema import Event, new_id

    m = site.plat.meta
    ev = m.get(Event, x["report"])
    rid = new_id("ev")
    d = ev.model_dump(mode="json")
    m.put(Event.model_validate({**d, "id": rid, "data": {**d["data"], **data}}))
    folder = report_dir(site.home, ev.station_id)
    shutil.copy(folder / f"{x['report']}.md", folder / f"{rid}.md")
    return rid, folder / f"{rid}.md"


def test_an_accepted_report_whose_document_changed_is_shown_not_accepted(fresh_screens):
    site = fresh_screens
    x = ids(site)
    c = site.client("eng")
    rid, doc = _report(site, x, accepted=True, verdict="accepted", reasons=[])
    assert c.get(f"/workspaces/{WS}/acceptance/{rid}").json()["accepted"] is True
    doc.write_text(doc.read_text() + "\nedited after it was written\n")
    got = c.get(f"/workspaces/{WS}/acceptance/{rid}").json()
    assert got["accepted"] is False and got["verdict"] == "not accepted" and got["document"]["verified"] is False
    assert str(site.home) not in got["document"]["problem"] and f"{rid}.md" in got["document"]["problem"]
    listed = {r["report_id"]: r for r in c.get(f"/workspaces/{WS}/acceptance").json()["reports"]}
    assert listed[rid]["accepted"] is False
    page = c.get(f"/web/workspaces/{WS}/acceptance/{rid}", headers=HTML).text
    assert "NOT ACCEPTED" in page and "no longer has the bytes" in page


@pytest.mark.parametrize("data", [{"written": False}, {"written": None}, {"accepted": "yes"},
                                  {"verdict": "Accepted"}])
def test_a_report_that_does_not_say_exactly_accepted_and_written_is_not_accepted(fresh_screens, data):
    site = fresh_screens
    x = ids(site)
    rid, _ = _report(site, x, **{"accepted": True, "verdict": "accepted", **data})
    c = site.client("eng")
    assert c.get(f"/workspaces/{WS}/acceptance/{rid}").json()["accepted"] is False
    listed = {r["report_id"]: r for r in c.get(f"/workspaces/{WS}/acceptance").json()["reports"]}
    assert listed[rid]["verdict"] == "not accepted"


def test_the_ledger_on_the_jobs_screen_checks_out(screens):
    """The ledger's checks read the store's versions; the screen reads it the way ``rplat ledger`` does."""
    led = screens.client("eng").get(f"/workspaces/{WS}/jobs").json()["ledger"]
    assert led["ok"] is True and led["problems"] == [] and len(led["rows"]) >= 2
    assert "source" not in led["settings"] and "path" not in led["settings"]


def test_a_rollouts_settings_file_is_named_not_located(screens):
    x = ids(screens)
    rule = screens.client("eng").get(f"/workspaces/{WS}/rollouts/{x['rollout']}").json()["report"]["started"]["rule"]
    assert rule["source"] == "improve.yaml"


def test_an_audit_that_cannot_run_is_said_and_never_shown_passing(screens, monkeypatch):
    import rplat.data.loader as loader

    def boom(*a, **k):
        raise OSError("the stats artifact cannot be read")

    monkeypatch.setattr(loader, "audit_view", boom)
    x = ids(screens)
    c = screens.client("eng")
    got = c.get(f"/workspaces/{WS}/datasets/{x['revision']}").json()["audit"]
    assert got["ok"] is False and "the audit could not run: OSError" in got["problem"]
    page = c.get(f"/web/workspaces/{WS}/datasets/{x['revision']}", headers=HTML).text
    assert "the audit could not run" in page and "Pass:" not in page


def test_an_experiment_whose_records_do_not_check_is_refused_by_name(fresh_screens):
    from rplat.agent.experimenter import START_EVENT
    from rplat.schema import Event, new_id

    site = fresh_screens
    x = ids(site)
    ev = site.plat.meta.get(Event, x["run"])
    bad = site.plat.meta.put(Event.model_validate({**ev.model_dump(mode="json"), "id": new_id("ev"),
                                                   "data": {"budget": "lots"}}))
    assert bad.type == START_EVENT
    c = site.client("eng")
    assert c.get(f"/workspaces/{WS}/experiments/{bad.id}").status_code == 409
    page = c.get(f"/web/workspaces/{WS}/experiments/{bad.id}", headers=HTML)
    assert page.status_code == 409 and "do not check" in page.text
    rows = {r["run_id"]: r for r in c.get(f"/workspaces/{WS}/experiments").json()["runs"]}
    assert rows[bad.id]["problem"] and rows[x["run"]]["problem"] is None


@pytest.mark.parametrize("query,status", [({"rung": "bc", "target": 1.5}, 422), ({"rung": "bc", "target": 0}, 422),
                                          ({"rung": "bc", "target": "nan"}, 422), ({"rung": "no such rung"}, 409),
                                          ({}, 200), ({"rung": "bc"}, 200)])
def test_advice_refuses_what_it_cannot_take(screens, query, status):
    x = ids(screens)
    c = screens.client("eng")
    got = c.get(f"/workspaces/{WS}/comparisons/{x['comparison']}/advice", params=query)
    assert got.status_code == status, got.text
    if status == 200:
        assert (got.json()["advice"] is None) == ("rung" not in query)
    page = c.get(f"/web/workspaces/{WS}/comparisons/{x['comparison']}/advice", params=query, headers=HTML)
    assert page.status_code == status


def test_the_advice_page_refuses_a_target_that_is_not_a_number(screens):
    x = ids(screens)
    c = screens.client("eng")
    path = f"/web/workspaces/{WS}/comparisons/{x['comparison']}/advice"
    assert c.get(path, params={"rung": "bc", "target": "lots"}, headers=HTML).status_code == 422
    assert c.get(path, params={"rung": "bc", "target": ""}, headers=HTML).status_code == 200


def test_a_fleet_run_or_rollout_id_that_is_not_one_is_not_found(screens):
    x = ids(screens)
    c = screens.client("eng")
    from rplat.schema import Round

    rnd = next(r for r in screens.plat.meta.find(Round) if r.workspace_id == WS)
    for path in (f"/workspaces/{WS}/rollouts/ro_0000000000000000", f"/workspaces/{WS}/fleet/runs/tp_0000000000000000",
                 f"/workspaces/{WS}/experiments/{x['report']}", f"/workspaces/{WS}/acceptance/{x['run']}",
                 f"/workspaces/{WS}/sessions/not-a-session"):
        assert c.get(path).status_code == 404, path
    # a plan that is a round's comparison plan, not a fleet run: said, never read as a fleet comparison
    from rplat.schema import Comparison

    plan = screens.plat.meta.get(Comparison, rnd.comparison_id).plan_id
    got = c.get(f"/workspaces/{WS}/fleet/runs/{plan}")
    assert got.status_code == 200 and got.json()["comparison"] is None and "fleet_run" in got.json()["refused"]
    page = c.get(f"/web/workspaces/{WS}/fleet/runs/{plan}", headers=HTML).text
    assert "fleet_run records" in page


def test_a_reports_write_error_and_reasons_name_files_never_the_servers_folders(fresh_screens):
    """A report whose document could not be written keeps the error as the platform wrote it; the page and the API
    name the file and leave out where the server keeps it, like every other reason they show."""
    site = fresh_screens
    x = ids(site)
    where = f"{site.home}/acceptance/elsewhere/not-for-the-reader"
    rid, _ = _report(site, x, written=False, write_error=f"PermissionError: [Errno 13] Permission denied: '{where}'",
                     reasons=[f"document {where} was not written"])
    c = site.client("eng")
    got = c.get(f"/workspaces/{WS}/acceptance/{rid}")
    page = c.get(f"/web/workspaces/{WS}/acceptance/{rid}", headers=HTML).text
    listed = c.get(f"/workspaces/{WS}/acceptance").text
    for text in (got.text, page, listed):
        assert str(site.home) not in text
    assert "not-for-the-reader" in got.json()["write_error"] and "not-for-the-reader" in page


def test_a_spend_section_that_does_not_parse_is_said_and_names_no_folder(fresh_screens):
    """``rplat ledger`` prints a settings problem (paid jobs are refused on it); the jobs screen says it too, and the
    API gives it with the settings file named, not located."""
    site = fresh_screens
    settings = site.home / "improve.yaml"
    settings.write_text(settings.read_text() + "spend: [not, a, mapping]\n")
    c = site.client("eng")
    got = c.get(f"/workspaces/{WS}/jobs")
    assert str(site.home) not in got.text
    problems = got.json()["ledger"]["settings"]["problems"]
    assert problems and all(p.startswith("improve.yaml: section spend must be a mapping") for p in problems)
    page = c.get(f"/web/workspaces/{WS}/jobs", headers=HTML).text
    assert "Settings problem (paid jobs refused)" in page and "spend must be a mapping" in page
    assert str(site.home) not in page


def test_an_export_grant_with_no_recorded_decision_is_not_listed_as_allowed(fresh_screens):
    """A grant row written past ``rplat data allow-export`` (no decision record behind it) does not count for the
    export, so the session screen does not list it as allowed; it says why it is not counted."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from export_helpers import side_door_grant

    from rplat.data.index import Index

    site = fresh_screens
    x = ids(site)
    idx = Index(site.home / "index")
    ep = next(e for e in idx.episodes(x["session"]) if "rlds" not in e.allowed_exports)
    side_door_grant(idx, ep.id, "rlds", member_id="mem_0000000000000abc")
    assert "rlds" in Index(site.home / "index").episode(ep.id).allowed_exports  # the index lists it
    c = site.client("eng")
    row = next(r for r in c.get(f"/workspaces/{WS}/sessions/{x['session']}").json()["episodes"]
               if r["episode_id"] == ep.id)
    assert "rlds" not in row["allowed_exports"]
    assert any("no recorded decision allows its rlds export" in p for p in row["export_problems"])
    page = c.get(f"/web/workspaces/{WS}/sessions/{x['session']}", headers=HTML).text
    assert "not counted: no recorded decision allows its rlds export" in page


def test_a_fleet_run_end_record_with_a_station_entry_that_is_not_one_still_reads(fresh_screens):
    """A run's end record is data: an entry in its stations list that is not a mapping is skipped on the fleet
    screen, never a server error."""
    from rplat.api.routes.fleet import RUN_ENDED
    from rplat.schema import Event, derived_id

    site = fresh_screens
    x = ids(site)
    m = site.plat.meta
    end = m.get(Event, derived_id("ev", x["plan"], RUN_ENDED))
    d = end.model_dump(mode="json")
    m.put(Event.model_validate({**d, "data": {**d["data"], "stations": [*d["data"]["stations"], "not a station"]}}))
    c = site.client("eng")
    assert c.get(f"/workspaces/{WS}/fleet").status_code == 200
    assert c.get(f"/web/workspaces/{WS}/fleet", headers=HTML).status_code == 200
    run = c.get(f"/workspaces/{WS}/fleet/runs/{x['plan']}")
    assert run.status_code == 200 and len(run.json()["run"]["stations"]) == len(d["data"]["stations"])
    assert c.get(f"/web/workspaces/{WS}/fleet/runs/{x['plan']}", headers=HTML).status_code == 200


def test_file_names_only_cuts_absolute_paths_and_leaves_everything_else():
    from rplat.api.routes._common import file_names_only, scrub

    assert file_names_only("denied: '/srv/home/acceptance/x.md'") == "denied: 'x.md'"
    assert file_names_only("/srv/home/improve.yaml: bad") == "improve.yaml: bad"
    assert file_names_only("1/2 of a/b/c, ev_x") == "1/2 of a/b/c, ev_x"
    assert scrub({"a": ["/x/y/z.md"], "n": 3, "/k/e/y": None}) == {"a": ["z.md"], "n": 3, "/k/e/y": None}
