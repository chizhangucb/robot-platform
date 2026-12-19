"""The v2 stage test (spec CHI-978, plan C13), on simulated stations only. Each test is one part of v2, run end to end
through the ``rplat`` commands (in process) on one fresh home:

- ten stations across two sites from one template: ``rplat fleet template`` and ``rplat fleet create -n 10
  --sites 2``, each station checked against the template, then ``rplat fleet run`` over all ten with a seeded bad
  station that the cross-station comparison flags, and one station seeded off its template that the check names;
- a canary rollout: a good checkpoint reaches all ten stations on real regression checks (paired trials through
  System 0 on each station), then a checkpoint with a seeded regression at the canary is rolled back: only the
  canary ever ran it, it is restored, and the other nine never changed; and a regression past the canary is rolled
  back by the rollout itself, which brings the canary back;
- line signals: ``rplat line run`` on the fake PLC answers each cycle start with one episode of the rolled out
  checkpoint and raises done, every signal logged with its time;
- exports: the recorded sessions are licensed and allowed to export through ``rplat data``, revised, exported with
  ``rplat export lerobot`` and loaded by a LeRobot v3.0 reader (``lerobot_v3_reader``, offline; LeRobot's own
  ``LeRobotDataset`` too when the ``lerobot`` extra is installed), every frame equal to the training view's.

The regression at the canary is seeded at the trial runner (``rplat.improve.promote.run_plan``, the seam the C02
tests use): a policy that is reliably worse on a 1 s sim episode does not exist, and the stage test must not be a
coin toss. Everything around it (start, promote, check, rollback, records) is the real path.

The whole v2 build is sim-proven by one command, ``uv run pytest`` (docs/status.md).
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "improve"), str(HERE.parent / "fleet")]

from a10_kit import RATE, WS, recipe_dict, train_small  # noqa: E402
from a11_kit import _measure  # noqa: E402
from lerobot_v3_reader import LeRobotFormatError, LeRobotV3Reader  # noqa: E402

N, SITES = 10, 2
PLAIN = {"FORCE_COLOR": None, "NO_COLOR": "1", "COLUMNS": "200"}
ANSI = re.compile(r"\x1b\[[0-9;]*m")


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    from rplat.safety import reset_stations

    for k in ("RPLAT_LOGIN", "RPLAT_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    reset_stations()
    yield
    reset_stations()


class Out:
    def __init__(self, r):
        self.code, self.text, self.stdout = r.exit_code, ANSI.sub("", r.output), r.stdout

    def json(self):
        return json.loads(self.stdout)


def rplat(*args, code=0) -> Out:
    from rplat.cli import build_app

    r = Out(CliRunner().invoke(build_app(), [str(a) for a in args], env=PLAIN))
    assert r.code == code, f"rplat {' '.join(map(str, args))}: exit {r.code}\n{r.text}"
    return r


def make_fleet():
    rplat("fleet", "template", "t")
    made = rplat("fleet", "create", "--template", "t", "-n", N, "--sites", SITES, "--json").json()
    return made


def station(p, name):
    from rplat.schema import Station

    return next(s for s in p.meta.find(Station, name=name) if s.workspace_id == WS)


# ---------------------------------------------------------------- ten stations across two sites from one template


def test_ten_stations_across_two_sites_from_one_template_and_a_seeded_bad_station_stands_out(tmp_path):
    from rplat.platform import Platform
    from rplat.schema import Site, Station, StationSnapshot, Template, new_id

    made = make_fleet()
    assert len(made["stations"]) == N and len(made["sites"]) == SITES
    shown = rplat("fleet", "show", "-t", "t", "--json").json()
    rows = shown["stations"]
    assert [r["station"] for r in rows] == [f"t-{k:02d}" for k in range(1, N + 1)]
    assert {r["site"] for r in rows} == {"site-1", "site-2"}
    by_site = {s: [r["station"] for r in rows if r["site"] == s] for s in ("site-1", "site-2")}
    assert len(by_site["site-1"]) == len(by_site["site-2"]) == N // SITES
    assert all(r["matches"] and r["differences"] == [] and r["snapshot_id"] for r in rows)

    p = Platform.ephemeral(tmp_path / "home")
    tpl = p.meta.find(Template, name="t")
    assert len(tpl) == 1 and shown["template_id"] == tpl[0].id  # one template made all ten
    assert len([s for s in p.meta.find(Station) if s.workspace_id == WS and s.name.startswith("t-")]) == N
    assert {s.name for s in p.meta.find(Site) if s.workspace_id == WS} == {"site-1", "site-2"}

    # the same trials on every station, side by side; one station's policy replies arrive late
    d = rplat("fleet", "run", "-t", "t", "-n", "2", "--workers", "2", "--inject-delay", "t-07=0.3", "--json").json()
    assert d["injected"] == {"t-07": 0.3} and d["diagnosis"] == "station" and d["flagged"] == ["t-07"], d
    per = {r["name"]: r for r in d["stations"]}
    assert set(per) == {f"t-{k:02d}" for k in range(1, N + 1)}
    assert all(r["judged"] == 2 and r["pending"] == 0 for r in per.values())
    assert per["t-07"]["successes"] == 0 and all(per[n]["successes"] == 2 for n in per if n != "t-07")
    again = rplat("fleet", "compare", d["plan_id"], "--json").json()  # the stored run reads back the same
    assert again["flagged"] == ["t-07"] and again["injected"] == {"t-07": 0.3}

    # and it is nobody else's
    other = new_id("ws")
    assert "no trial plan" in rplat("fleet", "compare", d["plan_id"], "--workspace", other, code=1).text
    rplat("fleet", "show", "-t", "t", "--workspace", other, code=2)

    # one station seeded off its template (re-enrolled at another control rate): the check against the template
    # names it and what differs, and only it
    st = station(p, "t-04")
    snap = p.meta.get(StationSnapshot, st.current_snapshot_id)
    off = p.meta.put(
        StationSnapshot(
            workspace_id=WS,
            station_id=st.id,
            version=snap.version + 1,
            devices=snap.devices,
            calibrations=snap.calibrations,
            safety_profile=dict(snap.safety_profile),
            control_hz=snap.control_hz / 2,
        )
    )
    p.meta.update(Station, st.id, current_snapshot_id=off.id)
    rows = {r["station"]: r for r in rplat("fleet", "show", "-t", "t", "--json", code=1).json()["stations"]}
    assert not rows["t-04"]["matches"] and rows["t-04"]["snapshot_id"] == off.id
    assert rows["t-04"]["differences"] == [
        f"control rate {snap.control_hz / 2:g} Hz, the template's is {snap.control_hz:g} Hz"
    ]
    assert all(r["matches"] and r["differences"] == [] for n, r in rows.items() if n != "t-04")


# ---------------------------------------------------------------- the trained home the next tests share


def _build(home: Path) -> dict:
    """Expert sessions on sim6, a revision and three checkpoints (good, a second good one, a deliberately worse one),
    each measured on this host; ten stations from one template, the good checkpoint promoted on all of them by the
    home's local owner."""
    from rplat.api.local_owner import ensure_local_owner
    from rplat.data.index import Index
    from rplat.fleet.template import find_template, wiring_for
    from rplat.improve.checkpoint import TrainRecipe, train_checkpoint
    from rplat.improve.promote import promote
    from rplat.safety import reset_stations

    t = train_small(home)
    p = t.platform
    cks = {"good": t.outcome.checkpoint.id}
    for name, over in (("good2", {"seed": 1}), ("worse", {"steps": 5})):
        cks[name] = train_checkpoint(
            p,
            revision_id=t.revised.revision.id,
            recipe=TrainRecipe.from_dict(recipe_dict(name=name, **over)),
            member_id=t.member,
        ).checkpoint.id
    for ck in cks.values():
        _measure(p, ck)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RPLAT_HOME", str(home))
        mp.setenv("RPLAT_ALLOW_FAKES", "1")
        made = make_fleet()
    with Index(home / "index").locked():
        owner = ensure_local_owner(p.meta)
    tpl = find_template(p.meta, WS, "t")
    for row in made["stations"]:
        promote(
            p,
            cks["good"],
            station=row["station"],
            member_id=owner,
            workspace_id=WS,
            wiring=wiring_for(tpl, row["station"]),
            allow_fakes=True,
        )
    reset_stations()
    return {
        "checkpoints": cks,
        "sessions": [r.session_id for r in t.sessions],
        "owner": owner,
        "stations": [r["station"] for r in made["stations"]],
    }


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    home = tmp_path_factory.mktemp("v2") / "home"
    return home, _build(home)


@pytest.fixture
def stage(golden, tmp_path):
    """A copy of the trained home for one test, at ``RPLAT_HOME``."""
    from rplat.platform import Platform

    src, facts = golden
    home = tmp_path / "home"
    shutil.copytree(src, home)
    return Platform.ephemeral(home), facts


# ---------------------------------------------------------------- canary rollout and rollback


def test_a_good_checkpoint_reaches_all_ten_then_a_seeded_regression_at_the_canary_rolls_back(stage, monkeypatch):
    from rollout_kit import seeded

    from rplat.improve import promote as pm
    from rplat.improve.promote import history
    from rplat.schema import Episode, Event, Rollout

    p, f = stage
    cks, names = f["checkpoints"], f["stations"]
    (p.home / "improve.yaml").write_text(
        "regression: {metric: success_rate, max_drop: 0.1, pairs: 1, episode_s: 1.0}\n"
    )

    def runs():
        return {n: history(p.meta, WS, station(p, n).id).runnable(n)[0] for n in names}

    def ran(ck):
        ids = {station(p, n).id: n for n in names}
        return sorted(
            {ids[e.station_id] for e in p.meta.find(Episode) if e.checkpoint_id == ck and e.station_id in ids}
        )

    assert set(runs().values()) == {cks["good"]}

    # a good checkpoint, real checks on every station: canary first, then stage by stage to all ten
    good = rplat("rollout", "start", cks["good2"], "-t", "t", "--json").json()
    assert good["status"] == "done" and good["not_restored"] == [], good
    checked = [s for stage_ in good["stages"] for s in stage_]
    assert [s["station"] for s in good["stages"][0]] == [names[0]]  # the canary goes alone
    assert sorted(s["station"] for s in checked) == names
    assert all(s["state"] == "passed" and s["runs"] == cks["good2"] for s in checked)
    for s in checked:  # each check is a real comparison of trials run on that station
        ev = p.meta.get(Event, s["check_event_id"])
        assert ev.data["comparison_id"] == s["comparison_id"] and ev.data["pairs"] == 1
    assert set(runs().values()) == {cks["good2"]} and ran(cks["good2"]) == names

    # a regression seeded at the canary: the rollout stops there and restores it
    canary = station(p, names[0])
    before = {n: [x.id for x in history(p.meta, WS, station(p, n).id).rows] for n in names}
    calls: list[str] = []
    monkeypatch.setattr(
        pm, "run_plan", lambda platform, plan, **kw: seeded(regress={canary.id}, calls=calls)(platform, plan)
    )
    bad = rplat("rollout", "start", cks["worse"], "-t", "t", "--json", code=3).json()
    assert bad["status"] == "rolled_back" and bad["not_restored"] == [], bad
    first = bad["stages"][0][0]
    assert first["station"] == names[0] and first["state"] == "regressed" and first["runs"] == cks["good2"]
    assert first["drop"] > first["max_drop"]
    assert calls == [canary.id]  # only the canary was ever checked
    assert all(s["state"] not in ("passed", "regressed") for st in bad["stages"][1:] for s in st)
    assert set(runs().values()) == {cks["good2"]}  # every station runs what it ran before
    after = {n: [x.id for x in history(p.meta, WS, station(p, n).id).rows] for n in names}
    assert all(after[n] == before[n] for n in names[1:])  # the other nine never changed
    rows = history(p.meta, WS, canary.id).rows
    assert [(x.action, x.checkpoint_id) for x in rows[-2:]] == [("promote", cks["worse"]), ("rollback", cks["good2"])]
    ro = p.meta.get(Rollout, bad["rollout_id"])
    assert ro.status == "rolled_back"
    status = rplat("rollout", "status", bad["rollout_id"])
    assert "ROLLED_BACK" in status.text and names[0] in status.text

    # a regressed checkpoint is refused there from now on
    again = rplat("rollout", "start", cks["worse"], "-t", "t", code=2)
    assert "has a recorded regression there" in again.text


def test_a_regression_past_the_canary_rolls_back_every_station_the_rollout_switched(stage, monkeypatch):
    """The canary passes and stage 2 regresses at its first station. That station's own check (A11) restores it; the
    canary, which passed and runs the new checkpoint, is brought back by the rollout's own rollback, never by a
    check. So this fails if the rollout's rollback is gone, where a regression at the canary alone would not."""
    from rollout_kit import seeded

    from rplat.improve import promote as pm
    from rplat.improve.promote import history, restore_intents
    from rplat.schema import Event, Rollout

    p, f = stage
    cks, names = f["checkpoints"], f["stations"]
    (p.home / "improve.yaml").write_text(
        "regression: {metric: success_rate, max_drop: 0.1, pairs: 1, episode_s: 1.0}\n"
    )
    ids = {n: station(p, n).id for n in names}
    before = {n: [x.id for x in history(p.meta, WS, ids[n]).rows] for n in names}
    assert {history(p.meta, WS, ids[n]).runnable(n)[0] for n in names} == {cks["good"]}
    calls: list[str] = []
    monkeypatch.setattr(
        pm, "run_plan", lambda platform, plan, **kw: seeded(regress={ids[names[1]]}, calls=calls)(platform, plan)
    )

    bad = rplat("rollout", "start", cks["worse"], "-t", "t", "--json", code=3).json()
    assert bad["status"] == "rolled_back" and bad["not_restored"] == [], bad
    canary, second = bad["stages"][0][0], bad["stages"][1][0]
    # the canary passed its check, then the rollback took the checkpoint off it ("off": a row after the promotion)
    assert canary["station"] == names[0] and canary["state"] == "off"
    assert p.meta.get(Event, canary["check_event_id"]).data["regressed"] is False
    assert second["station"] == names[1] and second["state"] == "regressed"
    assert calls[:2] == [ids[names[0]], ids[names[1]]]  # the canary was checked first and passed
    assert all(s["state"] not in ("passed", "regressed") for st in bad["stages"][2:] for s in st)

    # every station runs what it ran before; the nine past stage 2 never changed
    assert {n: history(p.meta, WS, ids[n]).runnable(n)[0] for n in names} == {n: cks["good"] for n in names}
    switched = {names[0], names[1]} | {
        s["station"] for s in bad["stages"][1] if s["state"] not in ("planned", "waiting")
    }
    assert all([x.id for x in history(p.meta, WS, ids[n]).rows] == before[n] for n in names if n not in switched)

    # the canary's way back is the rollout's own restore (a restore_to tied to this rollout), not a check's
    h = history(p.meta, WS, ids[names[0]])
    assert [(x.action, x.checkpoint_id) for x in h.rows[-2:]] == [("promote", cks["worse"]), ("rollback", cks["good"])]
    intents = restore_intents(p.meta, WS, h.rows[-1])
    assert [i.data["context"]["rollout_id"] for i in intents] == [bad["rollout_id"]]
    # the regressed station's way back is its own check's restore, named by the rollout as already done
    h2 = history(p.meta, WS, ids[names[1]])
    assert [(x.action, x.checkpoint_id) for x in h2.rows[-2:]] == [("promote", cks["worse"]), ("rollback", cks["good"])]
    assert restore_intents(p.meta, WS, h2.rows[-1]) == []
    assert p.meta.get(Rollout, bad["rollout_id"]).status == "rolled_back"


# ---------------------------------------------------------------- line signals through the fake PLC


def test_the_fake_plc_starts_each_cycle_and_the_station_raises_done(stage):
    from rplat.fleet.line import SIGNAL_EVENT
    from rplat.schema import Episode, Event

    p, f = stage
    ck = f["checkpoints"]["good"]
    r = rplat(
        "line",
        "run",
        "--station",
        "sim6",
        "--line",
        "fake",
        "--cycles",
        "2",
        "--simulate-line",
        "--episode-s",
        "0.4",
        "--checkpoint",
        ck,
        "--json",
    ).json()
    assert r["cycles"] == 2 and not r["ended"] and not r["line_error"], r
    log = r["log"]
    for n in (1, 2):
        seen = [e["kind"] if e["kind"] != "signal" else f"{e['signal']}={e['value']}" for e in log if e["cycle"] == n]
        assert seen == ["cycle_start=True", "motion_started", "done=False", f"count={n}", "done=True"], seen
    starts = [e for e in log if e.get("signal") == "cycle_start"]
    dones = [e for e in log if e.get("signal") == "done" and e["value"] is True]
    assert len(starts) == len(dones) == 2
    for s, d in zip(starts, dones):
        assert 0 < s["t_ns"] < d["t_ns"] and 0 < s["wall_ns"] < d["wall_ns"]
    stored = p.meta.find(Event, type=SIGNAL_EVENT)
    assert [e.data["t_ns"] for e in stored] == [e["t_ns"] for e in log]
    session = r["session"]
    eps = [e for e in p.meta.find(Episode) if e.session_id == session["session_id"]]
    assert len(eps) == 2 and {e.checkpoint_id for e in eps} == {ck}  # the trained policy ran each cycle
    assert session["file_state"] == "sealed and indexed"


# ---------------------------------------------------------------- exports load in a LeRobot reader


def test_the_recorded_sessions_export_as_lerobot_and_load_frame_for_frame(stage, tmp_path):
    from a10_kit import datasets

    from rplat.data import loader
    from rplat.station.loop import ensure_task
    from rplat.schema import DatasetRevision

    p, f = stage
    sessions = f["sessions"]
    recipe = {
        "name": "v2-export",
        "task": ensure_task(p.meta, WS).id,
        "sessions": sessions,
        "steps": [{"step": "integrity"}, {"step": "curate"}, {"step": "stats"}],
    }
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(recipe))

    def revise():
        return rplat("--json", "data", "revise", "--recipe", tmp_path / "recipe.yaml").json()["revision_id"]

    # the documented order (ADR 0016): decide the licence, revise so the meta copy carries it, allow the export,
    # revise again so the copy carries the grant, export
    rplat("data", "license", *sessions, "internal")
    first = revise()
    refused = rplat("export", "lerobot", first, "--out", tmp_path / "refused", code=1)  # not allowed yet
    assert "does not allow a lerobot export" in refused.text and not (tmp_path / "refused").exists()
    rplat("data", "allow-export", *sessions, "lerobot")
    rid = revise()
    out = tmp_path / "lerobot"
    done = rplat("--json", "export", "lerobot", rid, "--out", out).json()

    rev = p.meta.get(DatasetRevision, rid)
    view = loader.training_view(datasets(p), rev)
    frames = list(view.frames())
    lengths = [len(view.episode_frames(e)) for e in view.episodes]
    assert len(lengths) == len(sessions) and all(n > 0 for n in lengths)

    lr = LeRobotV3Reader(out)
    assert lr.num_episodes == done["episodes"] == len(lengths) and lr.num_frames == done["frames"] == len(frames)
    assert [e["length"] for e in lr.episodes] == lengths and lr.fps == int(RATE)
    np.testing.assert_allclose(lr.column("action"), np.array([x.applied for x in frames]), atol=1e-6)
    np.testing.assert_allclose(lr.column("observation.state"), np.array([x.state for x in frames]), atol=1e-6)
    assert lr.column("intervention").tolist() == [x.takeover_phase == "correcting" for x in frames]
    assert lr.column("control_source").tolist() == [x.control_source for x in frames]
    item = lr[0]
    assert item["task"] == lr.tasks[0] and item["action"].shape == (6,) and item["observation.state"].shape == (6,)
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["source"] == "sim" and info["total_frames"] == len(frames)

    if importlib.util.find_spec("lerobot") is not None:  # with the extra, LeRobot's own reader agrees
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds = LeRobotDataset("rplat/v2", root=out)
        assert ds.num_episodes == lr.num_episodes and ds.num_frames == lr.num_frames and ds[0]["task"] == item["task"]

    # the reader refuses what LeRobot would: a reader that takes anything proves nothing
    for name, spoil, why in SPOILS:
        bad = tmp_path / f"spoiled-{name}"
        shutil.copytree(out, bad)
        spoil(bad)
        with pytest.raises(LeRobotFormatError, match=why):
            LeRobotV3Reader(bad)


def _edit_info(**kv):
    def edit(root: Path) -> None:
        f = root / "meta" / "info.json"
        info = json.loads(f.read_text())
        info.update(kv)
        f.write_text(json.dumps(info))

    return edit


def _drop_column(col):
    def edit(root: Path) -> None:
        import pyarrow.parquet as pq

        for f in (root / "data").glob("*/*.parquet"):
            t = pq.read_table(f)
            pq.write_table(t.drop_columns([col]), f)

    return edit


def _shift_timestamps(root: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    for f in (root / "data").glob("*/*.parquet"):
        t = pq.read_table(f)
        ts = t.column("timestamp").to_numpy() + np.float32(0.5)
        pq.write_table(t.set_column(t.schema.get_field_index("timestamp"), "timestamp", pa.array(ts)), f)


SPOILS = [
    ("version", _edit_info(codebase_version="v2.1"), "codebase_version 'v2.1' is not v3.0"),
    ("frames", _edit_info(total_frames=1), "info.json says"),
    ("column", _drop_column("observation.state"), r"columns \['observation.state'\] are missing"),
    ("timestamps", _shift_timestamps, "timestamps are off frame_index / fps"),
]


# ---------------------------------------------------------------- the close-out: docs/status.md


def test_every_feature_row_names_collected_tests_or_says_not_proven():
    """docs/status.md has a row for every plan section, and every test id it names is collected (a renamed or
    deleted test fails here); a row with no test says not proven; and a test is tagged ``(nightly)`` right after it
    exactly when it is marked ``slow`` (CI runs it nightly, not per pull request)."""
    import subprocess

    root = HERE.parents[1]
    plan = (root / "docs" / "build-plan.md").read_text(encoding="utf-8")
    sections = re.findall(r"^## ([FABC][0-9]{2}) ", plan, flags=re.M)
    text = (root / "docs" / "status.md").read_text(encoding="utf-8")
    table = text.split("## Features", 1)[1].split("\n## ", 1)[0]
    rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| ([FABC][0-9]{2}) \|.*$", table, flags=re.M)}
    assert sorted(rows) == sorted(sections), set(rows) ^ set(sections)
    ids, tagged = [], set()
    for pr, row in rows.items():
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 4 and cells[3], row
        found = re.findall(r"`(tests/[^`]+::[^`]+)`", cells[2])
        assert found or cells[2].startswith("not proven"), row
        ids += found
        tagged |= set(re.findall(r"`(tests/[^`]+::[^`]+)` \(nightly\)", cells[2]))
        assert cells[2].count("(nightly)") == len(re.findall(r"` \(nightly\)", cells[2])), (
            f"{pr}: (nightly) must follow the test it tags: {row}"
        )

    def collect(*args):
        r = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args, *ids],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert r.returncode in (0, 5), r.stdout[-3000:] + r.stderr[-3000:]  # 5: -m slow selected none
        got = {line.strip() for line in r.stdout.splitlines() if "::" in line}
        return {t for t in ids if t in got or any(g.startswith(t + "[") for g in got)}

    missing = set(ids) - collect()
    assert not missing, sorted(missing)
    slow = collect("-m", "slow")
    assert tagged == slow, (
        f"tagged (nightly) but not slow: {sorted(tagged - slow)}; slow but not tagged: {sorted(slow - tagged)}"
    )
