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
# the route modules of the C10 screens, and the agent motion screen (C08) built the same way
C10_MODULES = ("experiments", "acceptance", "fleet", "tasks", "recorded", "jobs", "team", "motion")


# ---------------------------------------------------------------- what the store holds


def ids(site):
    """The records the screens show, by what they are."""
    from rplat.agent.experimenter import START_EVENT
    from rplat.eval.acceptance import EVENT as REPORT
    from rplat.schema import Checkpoint, Comparison, DatasetRevision, Event, Rollout, Station, Task, Template, TrialPlan

    m = site.plat.meta

    def mine(cls, **kw):
        return sorted((r for r in m.find(cls, **kw) if r.workspace_id == WS), key=lambda r: r.id)

    stations = {s.name: s.id for s in mine(Station)}
    from rplat.data.index import Index

    sessions = [s.id for s in Index(site.home / "index").sessions() if s.workspace_id == WS]
    fleet_plans = {e.data["plan_id"] for e in mine(Event, type="fleet_run")}
    from rplat.agent.motion import EV_REVIEWED, EV_SUBMITTED

    reviewed = {e.data["sha256"] for e in mine(Event, type=EV_REVIEWED)}
    motions = sorted(e.data["sha256"] for e in mine(Event, type=EV_SUBMITTED))
    return {
        "stations": stations,
        "sim6": stations["sim6"],
        "cell01": stations["sim cell-01"],
        "task": mine(Task)[0].id,
        "template": mine(Template)[0].id,
        "rollout": mine(Rollout)[0].id,
        "plan": next(p.id for p in mine(TrialPlan) if p.id in fleet_plans),
        "run": mine(Event, type=START_EVENT)[0].id,
        "report": mine(Event, type=REPORT)[0].id,
        "checkpoint": mine(Checkpoint)[0].id,
        "revision": mine(DatasetRevision)[0].id,
        "comparison": mine(Comparison)[0].id,
        "session": sessions[0],
        "motion": next(m for m in motions if m in reviewed),
        "motion2": next(m for m in motions if m not in reviewed),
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
        f"/workspaces/{WS}/agent/motion": [x["motion"][:12], x["motion2"][:12], "approved", "not reviewed"],
        f"/workspaces/{WS}/agent/motion/{x['motion']}": [x["motion"], "approved", "pan out and back", "Waypoints"],
        f"/workspaces/{WS}/agent/motion/{x['motion2']}": [x["motion2"], "not reviewed", "Waypoints"],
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
    for path in (
        f"/web/workspaces/{WS}/experiments/{x['run']}",
        f"/web/workspaces/{WS}/agent/calls",
        f"/web/workspaces/{WS}/agent/motion/{x['motion2']}",
    ):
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
    from rplat.agent.motion import EV_SUBMITTED
    from rplat.agent.server import CHANNEL_EVENT
    from rplat.eval.acceptance import EVENT as REPORT
    from rplat.schema import (
        Checkpoint,
        DatasetRevision,
        Event,
        Judge,
        Recipe,
        Rollout,
        Site,
        Station,
        Task,
        Template,
        TrainingJob,
        TrialPlan,
        is_id,
        new_id,
    )

    m = site.plat.meta
    copies: dict[str, str] = {}
    planted = []
    for cls, prefix, kw in (
        (Site, "site", {}),
        (Template, "tpl", {}),
        (Station, "sta", {}),
        (Judge, "jdg", {}),
        (Task, "task", {}),
        (Recipe, "rcp", {}),
        (DatasetRevision, "ds", {}),
        (TrainingJob, "job", {}),
        (Checkpoint, "ck", {}),
        (TrialPlan, "tp", {}),
        (Rollout, "ro", {}),
        (Event, "ev", {"type": START_EVENT}),
        (Event, "ev", {"type": REPORT}),
        (Event, "ev", {"type": CHANNEL_EVENT}),
        (Event, "ev", {"type": "fleet_run"}),
        (Event, "ev", {"type": EV_SUBMITTED}),
    ):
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
    asks = [
        f"/workspaces/{WS}/tasks/{by_kind['task']}",
        f"/workspaces/{WS}/checkpoints/{by_kind['ck']}",
        f"/workspaces/{WS}/datasets/{by_kind['ds']}",
        f"/workspaces/{WS}/rollouts/{by_kind['ro']}",
        f"/workspaces/{WS}/fleet/runs/{by_kind['tp']}",
        f"/workspaces/{WS}/stations/{by_kind['sta']}/twin",
        f"/workspaces/{WS}/stations/{by_kind['sta']}/changeover",
    ]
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

    mods = C10_MODULES
    out = []
    for path, route, perms in auth.walk_routes(app.routes):
        mod = getattr(getattr(route, "endpoint", None), "__module__", "")
        if mod.rsplit(".", 1)[-1] in mods and "GET" in getattr(route, "methods", ()):
            out.append((path, perms))
    return out


def _filled(path: str, x: dict) -> str:
    fill = {
        "workspace_id": WS,
        "station_id": x["sim6"],
        "plan_id": x["plan"],
        "rollout_id": x["rollout"],
        "run_id": x["run"],
        "report_id": x["report"],
        "task_id": x["task"],
        "checkpoint_id": x["checkpoint"],
        "comparison_id": x["comparison"],
        "session_id": x["session"],
        "revision_id": x["revision"],
        "sha": x["motion"],
    }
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
    assert not any(
        p.startswith(f"/web/workspaces/{WS}/define") or p.startswith(f"/web/workspaces/{WS}/experiments") for p in pages
    )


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


@pytest.mark.parametrize("data", [{"written": False}, {"written": None}, {"accepted": "yes"}, {"verdict": "Accepted"}])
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
    bad = site.plat.meta.put(
        Event.model_validate({**ev.model_dump(mode="json"), "id": new_id("ev"), "data": {"budget": "lots"}})
    )
    assert bad.type == START_EVENT
    c = site.client("eng")
    assert c.get(f"/workspaces/{WS}/experiments/{bad.id}").status_code == 409
    page = c.get(f"/web/workspaces/{WS}/experiments/{bad.id}", headers=HTML)
    assert page.status_code == 409 and "do not check" in page.text
    rows = {r["run_id"]: r for r in c.get(f"/workspaces/{WS}/experiments").json()["runs"]}
    assert rows[bad.id]["problem"] and rows[x["run"]]["problem"] is None


@pytest.mark.parametrize(
    "query,status",
    [
        ({"rung": "bc", "target": 1.5}, 422),
        ({"rung": "bc", "target": 0}, 422),
        ({"rung": "bc", "target": "nan"}, 422),
        ({"rung": "no such rung"}, 409),
        ({}, 200),
        ({"rung": "bc"}, 200),
    ],
)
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
    for path in (
        f"/workspaces/{WS}/rollouts/ro_0000000000000000",
        f"/workspaces/{WS}/fleet/runs/tp_0000000000000000",
        f"/workspaces/{WS}/experiments/{x['report']}",
        f"/workspaces/{WS}/acceptance/{x['run']}",
        f"/workspaces/{WS}/sessions/not-a-session",
    ):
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
    rid, _ = _report(
        site,
        x,
        written=False,
        write_error=f"PermissionError: [Errno 13] Permission denied: '{where}'",
        reasons=[f"document {where} was not written"],
    )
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
    row = next(
        r for r in c.get(f"/workspaces/{WS}/sessions/{x['session']}").json()["episodes"] if r["episode_id"] == ep.id
    )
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


# ---------------------------------------------------------------- round 1: a list says what its record's own read says


def test_a_rollout_whose_records_do_not_check_is_listed_refused_never_done(fresh_screens):
    """A rollout record that says done with no start record behind it: ``rplat rollout status ID`` and the rollout's
    page refuse it, so the fleet's list does too (no status, never a green done)."""
    from rplat.fleet import rollout as ro
    from rplat.schema import Rollout

    site = fresh_screens
    x = ids(site)
    sid = x["cell01"]
    bad = site.plat.meta.put(
        Rollout(
            workspace_id=WS, checkpoint_id=ids(site)["checkpoint"], station_ids=(sid,), stages=((sid,),), status="done"
        )
    )
    with pytest.raises(ro.RolloutRefused, match="start record is missing"):
        ro.status(site.plat, bad.id, workspace_id=WS)
    c = site.client("eng")
    rows = {r["id"]: r for r in c.get(f"/workspaces/{WS}/fleet").json()["rollouts"]}
    assert rows[bad.id]["status"] is None and rows[bad.id]["current_stage"] is None
    assert "start record is missing" in rows[bad.id]["refused"]
    assert rows[bad.id]["refused"] == c.get(f"/workspaces/{WS}/rollouts/{bad.id}").json()["refused"]
    good = c.get(f"/workspaces/{WS}/rollouts/{x['rollout']}").json()["report"]  # one that checks: as its page says
    assert rows[x["rollout"]]["refused"] is None and rows[x["rollout"]]["status"] == good["status"]
    page = c.get(f"/web/workspaces/{WS}/fleet", headers=HTML).text
    row = re.search(rf"<tr><td>[^\n]*{bad.id}.*?</tr>", page, re.S).group(0)
    assert 'pill bad">refused' in row and "good" not in row and "done" not in row.split("refused", 1)[1]


def test_a_fleet_run_whose_comparison_does_not_read_is_listed_refused_never_ended(fresh_screens):
    """A second ``fleet_run`` record for the same plan: ``rplat fleet compare`` and the run's page refuse to read
    it, so the fleet's list shows the run refused, not ended."""
    from rplat.schema import Event, new_id

    site = fresh_screens
    x = ids(site)
    m = site.plat.meta
    run = next(e for e in m.find(Event, type="fleet_run") if e.data.get("plan_id") == x["plan"])
    m.put(Event.model_validate({**run.model_dump(mode="json"), "id": new_id("ev")}))
    c = site.client("eng")
    detail = c.get(f"/workspaces/{WS}/fleet/runs/{x['plan']}").json()["refused"]
    assert detail and "2 fleet_run records" in detail
    rows = [r for r in c.get(f"/workspaces/{WS}/fleet").json()["runs"] if r["plan_id"] == x["plan"]]
    assert len(rows) == 2 and all(r["refused"] == detail for r in rows)
    page = c.get(f"/web/workspaces/{WS}/fleet", headers=HTML).text
    runs = page[page.index("<h2>Fleet runs</h2>") :]
    assert runs.count('pill bad">refused') == 2 and 'pill good">ended' not in runs


def test_a_regression_check_outside_its_stations_history_is_listed_refused_never_held(fresh_screens):
    """A check written past ``rplat promotion check`` (an id outside the station's sequence): ``rplat promotion
    history`` refuses the station's history, so the acceptance list shows its checks refused with no verdict."""
    from rplat.improve.promote import CHECK_EVENT, PromotionRefused, history
    from rplat.schema import Event, new_id

    site = fresh_screens
    m = site.plat.meta
    real = next(e for e in m.find(Event, type=CHECK_EVENT) if e.workspace_id == WS)
    planted = m.put(
        Event.model_validate(
            {
                **real.model_dump(mode="json"),
                "id": new_id("ev"),
                "data": {**real.data, "regressed": False, "reasons": []},
            }
        )
    )
    with pytest.raises(PromotionRefused):
        history(m, WS, real.station_id)
    c = site.client("eng")
    rows = {r["id"]: r for r in c.get(f"/workspaces/{WS}/acceptance").json()["checks"]}
    for rid in (real.id, planted.id):
        assert rows[rid]["regressed"] is None and "promotion history does not check" in rows[rid]["refused"]
    others = [r for r in rows.values() if r["station_id"] != real.station_id]
    assert all(r["refused"] is None for r in others)
    page = c.get(f"/web/workspaces/{WS}/acceptance", headers=HTML).text
    row = re.search(rf"<tr><td>[^\n]*{planted.id}.*?</tr>", page, re.S).group(0)
    assert 'pill bad">refused' in row and "held" not in row


def test_a_record_that_breaks_its_read_another_way_is_listed_refused_and_the_list_still_reads(screens, monkeypatch):
    """A stored record of the wrong shape breaks a read with a KeyError or a TypeError, not the read's own refusal:
    the row and the record's page say it is refused and what broke; the rest of the fleet still shows."""
    from rplat.fleet import compare as fc
    from rplat.fleet import rollout as ro
    from rplat.improve import promote

    def broken(kind):
        def read(*a, **k):
            raise kind("stations")

        return read

    monkeypatch.setattr(ro, "status", broken(KeyError))
    monkeypatch.setattr(fc, "load_comparison", broken(TypeError))
    x = ids(screens)
    c = screens.client("eng")
    fleet = c.get(f"/workspaces/{WS}/fleet").json()
    assert all(r["refused"] == "its records do not read (KeyError: 'stations')" for r in fleet["rollouts"])
    assert all(r["refused"] == "its records do not read (TypeError: stations)" for r in fleet["runs"])
    assert {s["name"] for s in fleet["sites"]} >= {"north", "south"} and fleet["stations"] >= 10
    assert c.get(f"/workspaces/{WS}/rollouts/{x['rollout']}").json()["refused"].startswith("its records do not read")
    assert c.get(f"/workspaces/{WS}/fleet/runs/{x['plan']}").json()["refused"].startswith("its records do not read")
    assert c.get(f"/web/workspaces/{WS}/fleet", headers=HTML).status_code == 200
    monkeypatch.setattr(promote, "history", broken(AttributeError))
    checks = c.get(f"/workspaces/{WS}/acceptance").json()["checks"]
    assert checks and all(r["regressed"] is None and "AttributeError" in r["refused"] for r in checks)


# ---------------------------------------------------------------- round 1: no page or answer says where the server keeps files


def _new_screen(app, path: str) -> bool:
    """Whether ``path`` is served by a C10 route module."""
    from starlette.routing import Match

    from rplat.api import auth

    scope = {
        "type": "http",
        "method": "GET",
        "path": path.split("?")[0],
        "root_path": "",
        "query_string": b"",
        "headers": [],
    }
    for _, route, _ in auth.walk_routes(app.routes):
        if route.matches(scope)[0] == Match.FULL:
            return getattr(route.endpoint, "__module__", "").rsplit(".", 1)[-1] in C10_MODULES
    return False


def _every_new_screen(site, c) -> dict[str, str]:
    """Every new page reachable by its links, plus every new screen by name, each with its API answer:
    path -> text."""
    pages = {p: t for p, (_, t) in crawl(c).items()}
    for path in screens_of(ids(site)):
        pages.setdefault("/web" + path, c.get("/web" + path, headers=HTML).text)
    out = {}
    for p, text in pages.items():
        if _new_screen(site.app, p):
            out[p] = text
            out[p.removeprefix("/web")] = c.get(p.removeprefix("/web")).text
    return out


@pytest.fixture
def deep_screens(screens_home, tmp_path):
    """The screens' records under a long absolute path, as a server keeps them."""
    home = tmp_path / "srv" / "rplat-homes-this-server-keeps" / "home"
    shutil.copytree(screens_home, home)
    return build_site(home)


def test_no_new_page_or_answer_says_where_the_server_keeps_its_files(deep_screens):
    """Crawl every new screen and its API answer of a home whose files live under a long absolute path, after the
    records that name files on the server: an experiment run whose config file changed after it read it, a report
    whose document could not be written, a settings section that does not parse. None says where the home is."""
    import hashlib

    from fence_kit import start_run

    from rplat.schema import Judge, Member

    site = deep_screens
    plat = site.plat
    member = next(m.id for m in plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
    judge = next(j.id for j in plat.meta.find(Judge) if j.workspace_id == WS and j.kind == "ground_truth")
    config = site.home / "operator" / "experiment.yaml"
    config.parent.mkdir()
    config.write_text("steps: 4\n")
    result, _, _ = start_run(
        plat,
        member,
        judge,
        config_file={"path": str(config), "sha256": hashlib.sha256(config.read_bytes()).hexdigest()},
    )
    config.write_text("steps: 8\n")
    x = ids(site)
    where = f"{site.home}/acceptance/elsewhere/not-for-the-reader"
    _report(
        site,
        x,
        written=False,
        write_error=f"PermissionError: [Errno 13] Permission denied: '{where}'",
        reasons=[f"document {where} was not written"],
    )
    settings = site.home / "improve.yaml"
    settings.write_text(settings.read_text() + "spend: [not, a, mapping]\n")
    c = site.client("eng")
    note = c.get(f"/workspaces/{WS}/experiments/{result['run_id']}").json()["config_note"]
    assert note.startswith("the config file experiment.yaml changed")
    seen = _every_new_screen(site, c)
    assert f"/web/workspaces/{WS}/experiments/{result['run_id']}" in seen and len(seen) > 60
    for path, text in seen.items():
        assert "rplat-homes-this-server-keeps" not in text, path


def test_an_experiment_refused_on_a_server_path_names_the_file_only(fresh_screens, monkeypatch):
    """A run whose records do not check, refused with a reason that names a file on the server: the 409, its page
    and the list name the file, never where the server keeps it."""
    import rplat.agent.experimenter as experimenter

    site = fresh_screens
    x = ids(site)
    where = f"{site.home}/operator/experiment.yaml"

    def refuse(platform, run_id, *a, **k):
        raise experimenter.ExperimentRefused(f"the seal's config file {where} does not match its record")

    monkeypatch.setattr(experimenter, "build_report", refuse)
    c = site.client("eng")
    got = c.get(f"/workspaces/{WS}/experiments/{x['run']}")
    page = c.get(f"/web/workspaces/{WS}/experiments/{x['run']}", headers=HTML)
    listed = c.get(f"/workspaces/{WS}/experiments")
    assert got.status_code == 409 and page.status_code == 409
    assert "config file experiment.yaml does not match" in got.json()["detail"]
    for text in (got.text, page.text, listed.text):
        assert str(site.home) not in text and "experiment.yaml" in text


# ---------------------------------------------------------------- round 1: what a person wrote is shown as model text is


INVISIBLE = ("\u200b", "\u200d", "\u2063", "\ufeff", "\u202e")


LONG = 3000  # characters of a hostile name: past every cap


def _hostile_names(site) -> None:
    """Names and notes people wrote, on every kind of record the new screens show: each with an invisible
    character and a run of its own capital letter far longer than any cap."""
    from rplat.agent.permissions import KeyStore
    from rplat.schema import DatasetRevision, Judge, Member, Recipe, Site, Station, Task, Template, Workspace, new_id

    m = site.plat.meta

    def first(cls, **kw):
        return next(r for r in sorted(m.find(cls, **kw), key=lambda r: r.id) if r.workspace_id == WS)

    def put(rec, **update):
        """``rec`` with ``update`` over it; a write-once record as a new one beside it (a new chain if it has one)."""
        d = {**rec.model_dump(), **update}
        try:
            m.put(type(rec).model_validate(d))
        except ValueError as e:
            if "write-once" not in str(e):
                raise
            d["id"] = new_id(rec.id.split("_")[0])
            if "key" in d and "previous_id" in d:
                d.update(key=f"{d['key']}-hostile", version=1, previous_id=None)
            m.put(type(rec).model_validate(d))

    put(first(Station, name="sim cell-03"), name="sim cell-0\u200b1")  # passes for sim cell-01
    put(first(Station, name="sim cell-04"), name="sim cell-04\u202e " + "L" * LONG)
    put(first(Site, name="north"), name="north\u2063" + "S" * LONG, timezone="UTC\u200b" + "Z" * LONG)
    put(
        first(Task),
        name="\u200bball" + "T" * LONG,
        success_criteria="\ufeffin the tray " + "C" * LONG,
        instruction="\u200d" + "I" * LONG,
    )
    put(first(Template), name="\u200bcell" + "P" * LONG)
    put(first(Judge), name="\u200btruth" + "J" * LONG)
    put(first(Recipe), name="\u200brecipe" + "R" * LONG)
    put(first(DatasetRevision), name="\u200brev" + "D" * LONG)
    put(
        next(x for x in sorted(m.find(Member), key=lambda r: r.id) if x.workspace_id == WS),
        display_name="\u200bperson" + "M" * LONG,
    )
    put(m.get(Workspace, WS), name="\u200bworkspace" + "W" * LONG)
    KeyStore(site.home).issue(level="R1", station="sim6", workspace_id=WS, name="\u200bkey" + "K" * LONG)


def test_what_a_person_wrote_reaches_a_new_page_escaped_visibly_and_cut_short(fresh_screens):
    """Station, site, task, template, judge, recipe, revision, member, workspace and key names, success criteria and
    instructions: on every new page no invisible character reaches the HTML raw (it is shown escaped, so a name
    cannot pass for another station's), each is cut in its own cell at its cap with its full length said, and no
    value at all (a reason that quotes a name too) runs past the page's cap. The API answers the record as is."""
    from rplat.api.web import NOTE_LIMIT, PAGE_LIMIT, USER_LIMIT

    site = fresh_screens
    _hostile_names(site)
    c = site.client("eng")
    seen = _every_new_screen(site, c)
    pages = {p: t for p, t in seen.items() if p.startswith("/web")}
    assert len(pages) > 30
    for path, text in pages.items():
        for ch in INVISIBLE:
            assert ch not in text, (path, hex(ord(ch)))
        run = re.search(r"([A-Z])\1{%d,}" % PAGE_LIMIT, text)
        assert run is None, (path, run.group(0)[:20] if run else None)
    every = "\n".join(pages.values())
    for letter, cap in (
        ("L", USER_LIMIT),
        ("S", USER_LIMIT),
        ("Z", USER_LIMIT),
        ("T", USER_LIMIT),
        ("P", USER_LIMIT),
        ("J", USER_LIMIT),
        ("R", USER_LIMIT),
        ("D", USER_LIMIT),
        ("M", USER_LIMIT),
        ("W", USER_LIMIT),
        ("K", USER_LIMIT),
        ("C", NOTE_LIMIT),
        ("I", NOTE_LIMIT),
    ):
        assert re.search(r"(?<!%s)%s{%d,%d}\.\.\. \(\d+ chars\)" % (letter, letter, cap - 30, cap), every), letter
    fleet = pages[f"/web/workspaces/{WS}/fleet"]
    assert "sim cell-0\\u200b1" in fleet and "sim cell-04\\u202e" in fleet  # shown escaped, never drawn
    assert "L" * LONG in c.get(f"/workspaces/{WS}/fleet").text  # the API answers data as recorded


def test_user_text_escapes_what_is_not_drawn_and_cuts_with_the_full_length():
    from rplat.api.web import NOTE_LIMIT, USER_LIMIT, _finalize, note_text, user_text

    assert user_text("sim cell-01") == "sim cell-01" and user_text(None) == "" and user_text(3) == "3"
    assert user_text("sim cell-0\u200b1") == "sim cell-0\\u200b1"
    assert user_text("a\nb\tc\x1b[2J") == "a\\nb\\tc\\x1b[2J"
    assert user_text("a" * USER_LIMIT) == "a" * USER_LIMIT
    assert user_text("a" * (USER_LIMIT + 1)) == "a" * USER_LIMIT + f"... ({USER_LIMIT + 1} chars)"
    assert note_text("b" * 1000) == "b" * NOTE_LIMIT + "... (1000 chars)"
    from markupsafe import Markup

    assert _finalize(Markup("<a>\u200b</a>")) == Markup("<a>\u200b</a>")  # a macro's markup: as it is
    assert _finalize("x\u200b") == "x\\u200b" and _finalize(None) is None and _finalize(2) == 2


# ---------------------------------------------------------------- agent motion (C08): checked reads, one workspace


def _motion_elsewhere(site, x) -> str:
    """The approved motion's artifact copied into the other workspace as a real one there (its bytes, its blob, its
    submit record), readable through the checked read in that workspace. Returns its sha256."""
    from rplat.agent import motion as M
    from rplat.schema import Event, Station

    plat = site.plat
    there = plat.meta.put(Station(workspace_id=OTHER, name="sim6"))
    doc = {**M.show(plat, x["motion"], workspace_id=WS)["artifact"], "workspace_id": OTHER, "station_id": there.id}
    data = M.artifact_bytes(doc)
    sha = M.sha256_hex(data)
    plat.blob.put(M.blob_key(OTHER, sha), data)
    plat.meta.put(
        Event(
            id=M.submitted_id(OTHER, sha),
            workspace_id=OTHER,
            station_id=doc["station_id"],
            type=M.EV_SUBMITTED,
            data={"sha256": sha, "blob_key": M.blob_key(OTHER, sha)},
        )
    )
    assert M.show(plat, sha, workspace_id=OTHER)["sha256"] == sha  # a real artifact, in its own workspace
    return sha


def test_another_workspaces_agent_motion_is_not_found_and_never_listed(fresh_screens):
    site = fresh_screens
    x = ids(site)
    theirs = _motion_elsewhere(site, x)
    c = site.client("eng")
    for p in (
        f"/workspaces/{WS}/agent/motion/{theirs}",
        f"/web/workspaces/{WS}/agent/motion/{theirs}",
        f"/workspaces/{WS}/agent/motion/{'0' * 64}",
        f"/workspaces/{WS}/agent/motion/not-a-sha256",
        f"/web/workspaces/{WS}/agent/motion/{x['motion'].upper()}",
    ):
        got = c.get(p, headers=HTML if p.startswith("/web") else {})
        assert got.status_code == 404, (p, got.status_code)
    for p in (f"/workspaces/{WS}/agent/motion", f"/web/workspaces/{WS}/agent/motion"):
        text = c.get(p, headers=HTML if p.startswith("/web") else {}).text
        assert theirs not in text and theirs[:12] not in text and x["motion"][:12] in text, p
    assert c.get(f"/workspaces/{WS}/agent/motion/{x['motion']}").status_code == 200


def test_an_agent_motion_whose_bytes_changed_is_refused_never_shown_approved(fresh_screens):
    """One byte of the approved artifact changed in the blob store: its page and answer are refused (409) with why,
    and its row says refused with nothing from its bytes. Nothing on either page says approved."""
    from pathlib import Path

    from rplat.agent.motion import blob_key

    site = fresh_screens
    x = ids(site)
    c = site.client("eng")
    assert c.get(f"/workspaces/{WS}/agent/motion/{x['motion']}").json()["reviews"]["ok"] is True
    p = Path(site.plat.blob.path(blob_key(WS, x["motion"])))
    b = bytearray(p.read_bytes())
    i = b.index(b'"speed": 0.5') + len(b'"speed": 0.')
    b[i] = ord("6")
    p.write_bytes(bytes(b))
    got = c.get(f"/workspaces/{WS}/agent/motion/{x['motion']}")
    assert got.status_code == 409 and "changed after it was submitted" in got.json()["detail"]
    page = c.get(f"/web/workspaces/{WS}/agent/motion/{x['motion']}", headers=HTML)
    assert page.status_code == 409 and "is refused" in page.text and "changed after it was submitted" in page.text
    assert "pill good" not in page.text and "Waypoints" not in page.text
    rows = {r["sha256"]: r for r in c.get(f"/workspaces/{WS}/agent/motion").json()["motions"]}
    assert "changed after it was submitted" in rows[x["motion"]]["problem"] and "review" not in rows[x["motion"]]
    assert rows[x["motion2"]]["problem"] is None and rows[x["motion2"]]["review"] == "not reviewed"
    listed = c.get(f"/web/workspaces/{WS}/agent/motion", headers=HTML).text
    assert listed.count('pill bad">refused') == 1 and 'pill good">approved' not in listed


def test_an_agent_motion_whose_read_breaks_another_way_is_listed_refused_and_the_list_still_reads(screens, monkeypatch):
    import rplat.agent.motion as M

    def broken(*a, **k):
        raise KeyError("binding")

    monkeypatch.setattr(M, "show", broken)
    x = ids(screens)
    c = screens.client("eng")
    rows = c.get(f"/workspaces/{WS}/agent/motion").json()["motions"]
    assert len(rows) == 2 and all(r["problem"] == "its records do not read (KeyError: 'binding')" for r in rows)
    got = c.get(f"/web/workspaces/{WS}/agent/motion/{x['motion']}", headers=HTML)
    assert got.status_code == 409 and "pill good" not in got.text
    assert 'pill good">approved' not in c.get(f"/web/workspaces/{WS}/agent/motion", headers=HTML).text
