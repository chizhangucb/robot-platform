"""The Collect screen's one action: collecting on a simulated station runs ``rplat collect`` itself, lands in the
workspace's store and on the coverage map, and is refused by name (nothing recorded) whenever it should not run."""
from __future__ import annotations

import sys

import pytest
from web_kit import HTML, ORIGIN, WS

POST = {**HTML, "origin": ORIGIN}


def _sessions(site):
    from rplat.schema import Session

    return {s.id for s in site.plat.meta.find(Session) if s.workspace_id == WS}


def test_the_collect_form_runs_rplat_collect_and_the_map_shows_it(fresh_site):
    from rplat.data.index import Index
    from rplat.schema import Member

    c = fresh_site.client("eng")
    sid = fresh_site.station_id
    before = c.get(f"/workspaces/{WS}/stations/{sid}/sessions").json()
    sessions = _sessions(fresh_site)
    r = c.post(f"/web/workspaces/{WS}/stations/{sid}/sessions", data={"episodes": "2", "teleop": "sim_leader"},
               headers=POST, follow_redirects=False)
    assert r.status_code == 303, r.text
    new = _sessions(fresh_site) - sessions
    assert len(new) == 1
    (ses,) = new
    assert r.headers["location"] == f"/web/workspaces/{WS}/stations/{sid}/sessions?done={ses}"
    after = c.get(f"/workspaces/{WS}/stations/{sid}/sessions").json()
    eps = [e for e in Index(fresh_site.home / "index").episodes(ses) if e.derived_from is None]
    finished = [e for e in eps if e.end_reason == "finished"]
    assert len(eps) == 2 and after["coverage"]["episodes"] == before["coverage"]["episodes"] + len(finished)
    eng = next(m for m in fresh_site.plat.meta.find(Member) if m.login_subject == "user:eng@example.com")
    assert all("teleop:sim_leader" in e.labels and f"by:{eng.id}" in e.labels for e in finished)
    page = c.get(r.headers["location"], headers=HTML)
    assert page.status_code == 200 and f"Collected session <span class=\"mono\">{ses}</span>" in page.text


def test_the_collect_api_route_answers_with_the_session(fresh_site):
    c = fresh_site.client("eng")
    r = c.post(f"/workspaces/{WS}/stations/{fresh_site.station_id}/sessions", json={"episodes": 1},
               headers={"origin": ORIGIN})
    assert r.status_code == 201, r.text
    got = r.json()
    assert got["session_id"] in _sessions(fresh_site) and got["committed"] == 1 and got["station_id"] == fresh_site.station_id


@pytest.mark.parametrize("body,status", [({"episodes": 0}, 422), ({"episodes": 21}, 422),
                                         ({"episodes": 1, "teleop": "keyboard"}, 422),
                                         ({"episodes": 1, "teleop": "nope"}, 422)])
def test_bad_input_is_refused_before_anything_runs(fresh_site, body, status):
    c = fresh_site.client("eng")
    before = _sessions(fresh_site)
    r = c.post(f"/workspaces/{WS}/stations/{fresh_site.station_id}/sessions", json=body, headers={"origin": ORIGIN})
    assert r.status_code == status, r.text
    form = c.post(f"/web/workspaces/{WS}/stations/{fresh_site.station_id}/sessions",
                  data={k: str(v) for k, v in body.items()}, headers=POST)
    assert form.status_code == status and 'class="note bad"' in form.text
    assert _sessions(fresh_site) == before


def test_a_station_that_is_not_simulated_is_refused_by_name(fresh_site):
    from rplat.schema import Station

    bench = fresh_site.plat.meta.put(Station(workspace_id=WS, name="bench-1")).id
    c = fresh_site.client("eng")
    r = c.post(f"/workspaces/{WS}/stations/{bench}/sessions", json={"episodes": 1}, headers={"origin": ORIGIN})
    assert r.status_code == 409 and "not a simulated station" in r.json()["detail"]
    page = c.get(f"/web/workspaces/{WS}/stations/{bench}/sessions", headers=HTML)
    assert page.status_code == 200 and "not a simulated station" in page.text
    assert f'action="/web/workspaces/{WS}/stations/{bench}/sessions"' not in page.text  # no form it would refuse


def test_a_second_station_with_the_same_name_is_refused_not_guessed(fresh_site):
    from rplat.schema import Station

    fresh_site.plat.meta.put(Station(workspace_id=WS, name="sim6"))
    before = _sessions(fresh_site)
    r = fresh_site.client("eng").post(f"/workspaces/{WS}/stations/{fresh_site.station_id}/sessions",
                                      json={"episodes": 1}, headers={"origin": ORIGIN})
    assert r.status_code == 409 and "not unique" in r.json()["detail"]
    assert _sessions(fresh_site) == before


def test_fakes_not_allowed_on_this_server_is_refused_with_the_commands_reason(seeded_home, tmp_path):
    import shutil

    from web_kit import build_site

    home = tmp_path / "home"
    shutil.copytree(seeded_home, home)
    s = build_site(home, allow_fakes=False)
    before = _sessions(s)
    r = s.client("eng").post(f"/workspaces/{WS}/stations/{s.station_id}/sessions", json={"episodes": 1},
                             headers={"origin": ORIGIN})
    assert r.status_code == 409 and "fake" in r.json()["detail"], r.text
    assert _sessions(s) == before


def test_one_collection_at_a_time(fresh_site):
    from rplat.api.routes import sessions

    assert sessions._RUNNING.acquire(blocking=False)
    try:
        r = fresh_site.client("eng").post(f"/workspaces/{WS}/stations/{fresh_site.station_id}/sessions",
                                          json={"episodes": 1}, headers={"origin": ORIGIN})
    finally:
        sessions._RUNNING.release()
    assert r.status_code == 409 and "another collection" in r.json()["detail"]


def _fake_command(monkeypatch, code: str) -> None:
    from rplat.api.routes import sessions

    monkeypatch.setattr(sessions, "collect_command", lambda **kw: [sys.executable, "-c", code])


def test_a_session_the_command_reports_but_the_store_lacks_is_refused(fresh_site, monkeypatch):
    _fake_command(monkeypatch, 'import json; print(json.dumps({"session_id": "ses_0000000000000000", "committed": 1}))')
    r = fresh_site.client("eng").post(f"/workspaces/{WS}/stations/{fresh_site.station_id}/sessions",
                                      json={"episodes": 1}, headers={"origin": ORIGIN})
    assert r.status_code == 409 and "not a session of station" in r.json()["detail"]


def test_a_command_that_stops_part_way_is_refused_with_its_words_and_its_session_named(fresh_site, monkeypatch):
    _fake_command(monkeypatch, 'import json, sys; print(json.dumps({"session_id": "ses_1111111111111111"})); '
                  'print("station check did not pass, nothing moved", file=sys.stderr); sys.exit(1)')
    r = fresh_site.client("eng").post(f"/web/workspaces/{WS}/stations/{fresh_site.station_id}/sessions",
                                      data={"episodes": "1"}, headers=POST)
    assert r.status_code == 409
    assert "station check did not pass" in r.text and "ses_1111111111111111 is kept" in r.text


def test_a_command_that_runs_too_long_gets_a_ctrl_c_and_is_refused(fresh_site, monkeypatch, tmp_path):
    from rplat.api.routes import sessions

    mark = tmp_path / "got-sigint"
    _fake_command(monkeypatch, "import threading, pathlib\n"
                  "try:\n    threading.Event().wait(30)\n"
                  f"except KeyboardInterrupt:\n    pathlib.Path({str(mark)!r}).write_text('sealed')\n")
    monkeypatch.setattr(sessions, "COLLECT_TIMEOUT_S", 1.0)
    r = fresh_site.client("eng").post(f"/workspaces/{WS}/stations/{fresh_site.station_id}/sessions",
                                      json={"episodes": 1}, headers={"origin": ORIGIN})
    assert r.status_code == 409 and "was stopped" in r.json()["detail"]
    assert mark.read_text() == "sealed"  # it was asked to stop like a person would, so it can seal its session
    assert sessions._RUNNING.acquire(blocking=False)
    sessions._RUNNING.release()


def test_a_command_stopped_at_its_timeout_names_the_session_it_sealed(fresh_site, monkeypatch):
    """Grok A14 #2: past the timeout the command is asked to stop, seals its session and says which; the refusal
    names it, as the fast-failure path does."""
    from rplat.api.routes import sessions

    _fake_command(monkeypatch, "import json, sys, threading\n"
                  "try:\n    threading.Event().wait(30)\n"
                  "except KeyboardInterrupt:\n"
                  "    print(json.dumps({'session_id': 'ses_abcdefghjkmnpqrt'}))\n"
                  "    print('interrupted: sealed', file=sys.stderr)\n    sys.exit(130)\n")
    monkeypatch.setattr(sessions, "COLLECT_TIMEOUT_S", 1.0)
    r = fresh_site.client("eng").post(f"/workspaces/{WS}/stations/{fresh_site.station_id}/sessions",
                                      json={"episodes": 1}, headers={"origin": ORIGIN})
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert "was stopped" in detail and "ses_abcdefghjkmnpqrt is kept" in detail, detail


def test_the_command_runs_on_the_servers_home_and_fakes_setting_whatever_the_cwd_says(seeded_home, tmp_path,
                                                                                      monkeypatch):
    """Grok A14 #3: ``rplat collect`` reads ``rplat.yaml`` from its cwd, which must not move it to another home or
    turn fakes on for a server that refuses them."""
    import shutil

    from rplat.api.routes import sessions
    from web_kit import build_site

    home = tmp_path / "home"
    shutil.copytree(seeded_home, home)
    s = build_site(home, allow_fakes=False)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    (elsewhere / "rplat.yaml").write_text(f"home: {tmp_path / 'other-home'}\nallow_fakes: true\n")
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(sessions, "collect_command", lambda **kw: [
        sys.executable, "-c", "import sys; from rplat.config import Config; c = Config.load(create_home=False); "
        "print(f'home={c.home} fakes={c.allow_fakes}', file=sys.stderr); sys.exit(1)"])
    r = s.client("eng").post(f"/workspaces/{WS}/stations/{s.station_id}/sessions", json={"episodes": 1},
                             headers={"origin": ORIGIN})
    assert r.status_code == 409
    assert f"home={home} fakes=False" in r.json()["detail"], r.json()["detail"]


def test_the_outlined_cells_are_where_the_next_collection_puts_the_ball(fresh_site):
    """Grok A14 #4: ``rplat collect --placement spread`` places from every sim episode on the station (trials
    too); the outlines must be the cells it really uses, in the number the form sends by default."""
    from rplat.data.index import Index
    from rplat.api.routes import sessions

    c = fresh_site.client("eng")
    sid = fresh_site.station_id
    view = c.get(f"/workspaces/{WS}/stations/{sid}/sessions").json()
    grid = sessions.grid_of("sim6")
    outlined = [(cell["i"], cell["j"]) for row in view["coverage"]["rows"] for cell in row if cell["next"]]
    assert view["coverage"]["next"] and len(view["coverage"]["next"]) == sessions.DEFAULT_EPISODES
    before = {s.id for s in Index(fresh_site.home / "index").sessions()}
    r = c.post(f"/workspaces/{WS}/stations/{sid}/sessions", json={"episodes": sessions.DEFAULT_EPISODES},
               headers={"origin": ORIGIN})
    assert r.status_code == 201, r.text
    new = [e for e in Index(fresh_site.home / "index").episodes(r.json()["session_id"])]
    assert r.json()["session_id"] not in before
    placed = [grid.cell(*e.initial_condition.objects["ball"][:2]) for e in sorted(new, key=lambda e: e.index)]
    assert placed == [tuple(x) for x in view["coverage"]["next"]]
    assert set(placed) == set(outlined)


def test_a_relative_home_still_means_the_servers_home_in_the_command(seeded_home, tmp_path, monkeypatch):
    """Found live: a server started on a relative home (``.tmp/live-home``) ran the command in its private cwd,
    where the same relative path is another place. Paths reach the command absolute, as the server reads them."""
    import shutil
    from pathlib import Path

    from rplat.api.routes import sessions
    from web_kit import build_site

    shutil.copytree(seeded_home, tmp_path / "home")
    monkeypatch.chdir(tmp_path)
    s = build_site(Path("home"), allow_fakes=True)
    monkeypatch.setattr(sessions, "collect_command", lambda **kw: [
        sys.executable, "-c", "import sys; from rplat.config import Config; c = Config.load(create_home=False); "
        "print(f'home={c.home} absolute={c.home.is_absolute()}', file=sys.stderr); sys.exit(1)"])
    r = s.client("eng").post(f"/workspaces/{WS}/stations/{s.station_id}/sessions", json={"episodes": 1},
                             headers={"origin": ORIGIN})
    assert r.status_code == 409
    said = r.json()["detail"].split("home=", 1)[1]
    assert said.endswith(" absolute=True"), said
    assert Path(said.removesuffix(" absolute=True")).resolve() == (tmp_path / "home").resolve()


def test_relative_slot_paths_reach_the_command_absolute():
    from pathlib import Path

    import yaml

    from rplat.api.routes import sessions
    from rplat.config import Config, SlotChoice

    cfg = Config(home=Path("rel-home"), meta=SlotChoice("sqlite", {"path": "db/meta.db"}),
                 blob=SlotChoice("local", {"root": "/abs/blobs"}), allow_fakes=False)
    d = yaml.safe_load(sessions.child_config(cfg))
    assert Path(d["home"]).is_absolute() and d["home"].endswith("rel-home")
    assert Path(d["meta"]["config"]["path"]).is_absolute() and d["meta"]["config"]["path"].endswith("db/meta.db")
    assert d["blob"]["config"]["root"] == "/abs/blobs" and d["allow_fakes"] is False
