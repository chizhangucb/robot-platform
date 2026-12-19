"""`rplat fleet` end to end on simulated stations: create from a template, run the same trials, compare."""

import json
import re

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.config import Config
from rplat.fleet import compare as fc
from rplat.platform import Platform
from rplat.schema import Event, InitialCondition, Station, Template, Trial, TrialPlan, new_id
from rplat.station import snapshot as snap

WS = snap.LOCAL_WORKSPACE_ID


#: CI (GITHUB_ACTIONS) makes rich style its errors, splitting option names with escape codes; read plain text
PLAIN = {"FORCE_COLOR": None, "NO_COLOR": "1", "COLUMNS": "200"}
ANSI = re.compile(r"\x1b\[[0-9;]*m")


class Plain:
    """A CLI result whose ``output`` has the terminal styling removed."""

    def __init__(self, r):
        self._r, self.output = r, ANSI.sub("", r.output)

    def __getattr__(self, name):
        return getattr(self._r, name)


def cli(*args):
    return Plain(CliRunner().invoke(build_app(), list(args), env=PLAIN))


def js(*args, code=0):
    r = cli(*args, "--json")
    assert r.exit_code == code, r.output
    return json.loads(r.stdout)


def fleet(n=3, sites=2):
    assert cli("fleet", "template", "t").exit_code == 0
    r = cli("fleet", "create", "--template", "t", "-n", str(n), "--sites", str(sites))
    assert r.exit_code == 0, r.output
    return r


def store(home):
    home.mkdir(parents=True, exist_ok=True)
    return Platform(Config(home=home, allow_fakes=True)).meta


def test_a_seeded_bad_station_stands_out_from_the_command_line(home):
    out = fleet(sites=1)  # one site, so t-02 is compared with both others
    assert "3 stations at 1 sites" in out.output and "each matches the template" in out.output
    shown = js("fleet", "show", "-t", "t")
    assert [(s["station"], s["site"], s["matches"]) for s in shown["stations"]] == [
        ("t-01", "site-1", True),
        ("t-02", "site-1", True),
        ("t-03", "site-1", True),
    ]
    d = js("fleet", "run", "-t", "t", "-n", "2", "--workers", "1", "--inject-delay", "t-02=0.3")
    assert d["diagnosis"] == "station" and d["flagged"] == ["t-02"], d
    assert d["injected"] == {"t-02": 0.3}
    rows = {r["name"]: r for r in d["stations"]}
    assert rows["t-02"]["successes"] == 0 and rows["t-01"]["successes"] == 2 == rows["t-03"]["successes"]
    assert all(r["pending"] == 0 and r["judged"] == 2 for r in rows.values())
    meta = store(home)
    trials = meta.find(Trial, plan_id=d["plan_id"])
    assert len(trials) == 6 and all(t.episode_id and t.success is not None for t in trials)
    # the stored run reads back the same, fault included
    again = js("fleet", "compare", d["plan_id"])
    assert again["diagnosis"] == "station" and again["flagged"] == ["t-02"] and again["injected"] == {"t-02": 0.3}
    text = cli("fleet", "compare", d["plan_id"]).output
    assert "injected fault: t-02 policy reply delay 0.300 s" in text and "diagnosis: station" in text
    # and is nobody else's
    r = cli("fleet", "compare", d["plan_id"], "--workspace", new_id("ws"))
    assert r.exit_code == 1 and "no trial plan" in r.output


def test_stations_run_side_by_side_in_worker_processes(home):
    fleet(n=2, sites=1)
    d = js("fleet", "run", "-t", "t", "-n", "1", "--workers", "2")
    assert d["timing"]["workers"] == 2 and d["diagnosis"] == "inconclusive"  # one trial each shows nothing
    assert d["fleet"]["judged"] == 2 and d["fleet"]["pending"] == 0


def test_a_station_that_cannot_run_leaves_its_trials_unjudged(home, monkeypatch):
    from rplat.station import loop

    fleet()
    real = loop.run_sim_session

    def blocked_at_t03(platform, wiring, **kw):
        if wiring.station == "t-03":
            raise loop.LoadRefused("seeded: this station refuses to start")
        return real(platform, wiring, **kw)

    monkeypatch.setattr(loop, "run_sim_session", blocked_at_t03)
    d = js("fleet", "run", "-t", "t", "-n", "1", "--workers", "1", code=1)
    assert d["diagnosis"] == "incomplete" and d["errors"] == {
        "t-03": "LoadRefused: seeded: this station refuses to start"
    }
    meta = store(home)
    t03 = next(s for s in meta.find(Station) if s.name == "t-03")
    assert [t.success for t in meta.find(Trial, plan_id=d["plan_id"]) if t.station_id == t03.id] == [None]
    ended = [e for e in meta.find(Event, type="fleet_run_ended") if e.data["plan_id"] == d["plan_id"]]
    assert "refuses to start" in ended[0].data["unjudged"]["2"]


def test_the_fleet_is_shown_by_site(home):
    fleet(n=3, sites=2)
    shown = js("fleet", "show", "-t", "t")
    assert [(s["station"], s["site"]) for s in shown["stations"]] == [
        ("t-01", "site-1"),
        ("t-02", "site-1"),
        ("t-03", "site-2"),
    ]


def test_a_station_off_its_template_stops_the_run_before_anything_moves(home):
    fleet()
    meta = store(home)
    s = next(s for s in meta.find(Station) if s.name == "t-02")
    meta.update(Station, s.id, current_snapshot_id=None)
    r = cli("fleet", "run", "-t", "t", "-n", "1", "--workers", "1")
    assert r.exit_code == 1 and "t-02: no snapshot" in r.output and "nothing ran" in r.output
    assert meta.find(TrialPlan) == []
    assert cli("fleet", "show", "-t", "t").exit_code == 1


@pytest.mark.parametrize("spec", ["t-09=0.3", "t-01", "t-01=-1", "t-01=nan", "t-01=inf", "t-01=x"])
def test_a_bad_fault_injection_is_refused_before_anything_runs(home, spec):
    fleet()
    r = cli("fleet", "run", "-t", "t", "-n", "1", "--inject-delay", spec)
    assert r.exit_code == 2 and "--inject-delay" in r.output
    assert store(home).find(TrialPlan) == []


def test_the_same_station_twice_in_a_fault_injection_is_refused(home):
    fleet()
    r = cli("fleet", "run", "-t", "t", "-n", "1", "--inject-delay", "t-01=0.1", "--inject-delay", "t-01=0.2")
    assert r.exit_code == 2 and "twice" in r.output


def test_without_fakes_allowed_nothing_is_made(tmp_path, monkeypatch):
    h = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(h))
    monkeypatch.delenv("RPLAT_ALLOW_FAKES", raising=False)
    r = cli("fleet", "template", "t")
    assert r.exit_code == 2 and "fake" in r.output
    assert not h.exists()
    r = cli("fleet", "create", "--template", "t", "-n", "2")
    assert r.exit_code == 2 and not h.exists()


def test_a_fleet_of_one_is_not_compared(home):
    fleet(n=1, sites=1)
    r = cli("fleet", "run", "-t", "t", "-n", "1")
    assert r.exit_code == 1 and "needs two" in r.output


def test_unknown_template_and_policy_are_refused(home):
    fleet(n=2, sites=1)
    assert cli("fleet", "run", "-t", "nope", "-n", "1").exit_code == 2
    r = cli("fleet", "run", "-t", "t", "-n", "1", "--policy", "bc")
    assert r.exit_code == 2 and "unknown policy" in r.output
    r = cli("fleet", "create", "--template", "t", "-n", "2", "--sites", "3", "--site", "a")
    assert r.exit_code == 2


def test_a_template_config_with_a_station_name_is_refused(home, tmp_path):
    cfg = tmp_path / "s.yaml"
    cfg.write_text("station: sim6\ncontrol_hz: 30\n")
    r = cli("fleet", "template", "t", "-c", str(cfg))
    assert r.exit_code == 2 and "names no station" in r.output


@pytest.mark.parametrize(
    "config, words",
    [
        ("robot: fake\n", "cannot hold this station config"),
        ("robot: kinematic\n", "cannot hold"),
        ("robot: so101_fakebus\n", "cannot hold"),
        ("robot: so101\n", "is a real arm"),
        ("renderer: bogus\n", "cannot hold"),
        ("renderer: splat\n", "cannot hold"),
        ("role: a/b\n", "cannot hold"),
    ],
)
def test_a_template_config_the_template_cannot_hold_is_refused_by_name(home, tmp_path, config, words):
    # round 1: `fleet template -c` crashed with a TypeError (or KeyError, ValueError) for these
    cfg = tmp_path / "s.yaml"
    cfg.write_text(config)
    r = cli("fleet", "template", "t", "-c", str(cfg))
    assert r.exit_code == 2 and isinstance(r.exception, SystemExit), r.output
    assert words in r.output and "Traceback" not in r.output
    assert store(home).find(Template) == []


def test_trials_are_judged_only_on_what_the_plan_says(home):
    meta = store(home)
    ck, st = new_id("ck"), [new_id("sta"), new_id("sta")]
    ic = InitialCondition(seed=0)
    plan = TrialPlan(
        workspace_id=WS,
        task_id=new_id("task"),
        task_version=1,
        checkpoint_ids=(ck,),
        sequential=False,
        trials=[
            {"index": i, "station_id": s, "pair": 0, "initial_condition": ic, "checkpoint_id": ck}
            for i, s in enumerate(st)
        ],
    )
    ok = {
        "episodes": [{"episode_id": None, "outcome": "success"}],
        "stopped": None,
        "checkpoint_id": ck,
        "file_state": "sealed and indexed",
    }
    runs = [
        fc.StationRun(st[0], "a", None, "StationBlocked: cam_front differs", 1.0),
        fc.StationRun(st[1], "b", {**ok, "stopped": "SafetyError: stop latch"}, None, 1.0),
    ]
    trials, why = fc.record_trials(meta, plan, runs)
    assert [t.success for t in trials] == [None, None]
    assert why == {0: "StationBlocked: cam_front differs", 1: "the session stopped: SafetyError: stop latch"}
    for bad, words in (
        ({**ok, "checkpoint_id": new_id("ck")}, "ran checkpoint"),
        ({**ok, "file_state": "unsealed"}, "file is unsealed"),
        (ok, "no stored episode"),
    ):
        again = TrialPlan(**{**plan.model_dump(), "id": new_id("tp")})
        _, why = fc.record_trials(
            meta, again, [fc.StationRun(st[0], "a", bad, None, 1.0), fc.StationRun(st[1], "b", bad, None, 1.0)]
        )
        assert words in why[0]


def test_a_plan_without_its_run_record_is_not_compared(home):
    meta = store(home)
    ck = new_id("ck")
    plan = meta.put(
        TrialPlan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            checkpoint_ids=(ck,),
            trials=[{"index": i, "station_id": new_id("sta"), "pair": 0, "checkpoint_id": ck} for i in range(2)],
        )
    )
    with pytest.raises(fc.ResultError, match="0 fleet_run records"):
        fc.load_comparison(meta, WS, plan.id)


@pytest.mark.parametrize("args", [["--target", "nan"], ["--target", "1.5"], ["--episode-s", "nan"], ["--seed", "-1"]])
def test_bad_run_settings_are_refused_before_anything_runs(home, args):
    fleet(n=2, sites=1)
    r = cli("fleet", "run", "-t", "t", "-n", "1", *args)
    assert r.exit_code == 2, r.output
    assert store(home).find(TrialPlan) == []


def _alive(pid):
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_killed_fleet_run_leaves_no_worker_running():
    # round 1: SIGKILL of `fleet run` left its spawned workers running, storing episodes no trial names
    import os
    import select
    import signal
    import subprocess
    import sys
    import time

    script = (
        "import sys, time\n"
        "from rplat.fleet import compare as fc\n"
        "with fc._worker_pool(2) as pool:\n"
        "    fs = [pool.submit(time.sleep, 120) for _ in range(2)]\n"
        "    time.sleep(1.0)\n"
        "    print(' '.join(str(p) for p in pool._processes), flush=True)\n"
        "    [f.result() for f in fs]\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    workers = []
    try:
        ready, _, _ = select.select([parent.stdout], [], [], 60)
        assert ready, "the pool never started"
        workers = [int(x) for x in parent.stdout.readline().split()]
        assert len(workers) == 2 and all(_alive(p) for p in workers)
    finally:
        os.kill(parent.pid, signal.SIGKILL)  # only the process this test started
        parent.wait()
    deadline = time.monotonic() + 10
    while any(_alive(p) for p in workers) and time.monotonic() < deadline:
        time.sleep(0.1)
    left = [p for p in workers if _alive(p)]
    for p in left:  # clean up this test's own orphans before failing
        os.kill(p, signal.SIGKILL)
    assert left == [], "workers outlived the killed fleet run"
