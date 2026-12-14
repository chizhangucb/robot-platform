"""Workspace scoping and lineage/impact queries (A09), on SQLite and the fake."""
import json
import time

import pytest
from typer.testing import CliRunner

from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.cli import build_app
from rplat.schema import (
    ALL_RECORDS,
    Checkpoint,
    Episode,
    Session,
    Site,
    Station,
    StationSnapshot,
    Trial,
    new_id,
)
from rplat.schema.examples import one_of_each
from rplat.store.integrity import refs_of
from rplat.store.lineage import impact, lineage, record_class
from rplat.store.scope import ScopedStore, WorkspaceMismatch, scoped

EXAMPLES = one_of_each()
WS = EXAMPLES[0].workspace_id
OTHER = new_id("ws")


@pytest.fixture(params=["sqlite", "fake"])
def meta(request, tmp_path):
    m = SQLiteStore(str(tmp_path / "r.sqlite")) if request.param == "sqlite" else FakeMetaStore()
    for r in EXAMPLES:
        m.put(r)
    return m


def of(cls):
    return next(r for r in EXAMPLES if isinstance(r, cls))


# ---- scoping ----


def test_a_cross_workspace_read_returns_nothing(meta):
    other = scoped(meta, OTHER)
    for r in EXAMPLES:
        with pytest.raises(KeyError, match="not found"):
            other.get(type(r), r.id)
        assert other.try_get(type(r), r.id) is None
    for cls in ALL_RECORDS:
        assert other.find(cls) == []
        assert other.find(cls, workspace_id=WS) == []  # asking for the other workspace through this one
    assert scoped(meta, WS).get(Station, of(Station).id) == of(Station)
    assert len(scoped(meta, WS).find(Station)) == 1


def test_a_missing_record_and_another_workspaces_record_look_the_same(meta):
    other = scoped(meta, OTHER)
    st = of(Station)
    with pytest.raises(KeyError) as a:
        other.get(Station, st.id)
    with pytest.raises(KeyError) as b:
        other.get(Station, new_id("sta"))
    assert "not found" in str(a.value) and "not found" in str(b.value)


def test_scoped_writes_stay_in_the_workspace(meta):
    other = scoped(meta, OTHER)
    with pytest.raises(WorkspaceMismatch):
        other.put(of(Station))
    with pytest.raises(KeyError):
        other.update(Station, of(Station).id, status="operating")
    assert meta.get(Station, of(Station).id) == of(Station)
    mine = other.put(Station(workspace_id=OTHER, name="theirs"))
    assert [s.id for s in other.find(Station)] == [mine.id]
    assert mine.id not in [s.id for s in scoped(meta, WS).find(Station)]
    assert other.update(Station, mine.id, status="operating").status == "operating"


def test_scoping_rules():
    with pytest.raises(ValueError, match="ws_"):
        ScopedStore(FakeMetaStore(), "not-a-workspace")
    s = scoped(FakeMetaStore(), WS)
    assert scoped(s, WS) is s
    with pytest.raises(WorkspaceMismatch):
        scoped(s, OTHER)


def test_lineage_and_impact_cannot_cross_workspaces(meta):
    # a record of another workspace that names this workspace's site
    site = of(Site)
    theirs = meta.put(Station(workspace_id=OTHER, name="theirs", site_id=site.id))
    mine = scoped(meta, WS)
    assert theirs.id not in {n.id for n in impact(mine, site.id)}  # not listed as a dependent
    other = scoped(meta, OTHER)
    chain = lineage(other, theirs.id)
    assert [(n.kind, n.found) for n in chain if n.id == site.id] == [("site", False)]  # named, never read
    with pytest.raises(KeyError):
        lineage(other, of(Station).id)  # this workspace's station is not theirs to trace
    assert impact(other, of(Station).id) == [] or all(n.id != of(Station).id for n in impact(other, site.id))


# ---- lineage ----


def test_lineage_goes_back_to_snapshot_revision_checkpoint_and_plan(meta):
    s = scoped(meta, WS)
    trial = of(Trial)
    nodes = lineage(s, trial.id)
    kinds = {n.kind for n in nodes}
    assert {"trial_plan", "checkpoint", "episode", "session", "station_snapshot"} <= kinds
    assert nodes[0].id == trial.id and nodes[0].depth == 0 and nodes[0].via == ""
    by_id = {n.id: n for n in nodes}
    snap = by_id[of(StationSnapshot).id]
    chain, cur = [], snap
    while cur.parent:  # the way back from the snapshot to the trial is a real chain of references
        chain.append(cur.kind)
        cur = by_id[cur.parent]
    assert chain[0] == "station_snapshot" and chain[-1] != "trial" and cur.id == trial.id
    assert len({n.id for n in nodes}) == len(nodes)
    assert by_id[of(Checkpoint).id].via.startswith("checkpoint_id")


def test_lineage_of_a_checkpoint_reaches_its_task(meta):
    ck = of(Checkpoint)
    assert any(n.kind == "task" for n in lineage(scoped(meta, WS), ck.id))


def test_lineage_of_a_missing_record_is_a_key_error(meta):
    with pytest.raises(KeyError):
        lineage(scoped(meta, WS), new_id("ck"))


def test_lineage_survives_a_reference_cycle():
    m = FakeMetaStore()
    snap, st = of(StationSnapshot), of(Station)  # the snapshot names its station; now the station names it back
    m.put(st)
    m.put(snap)
    m.update(Station, st.id, current_snapshot_id=snap.id)
    nodes = lineage(scoped(m, WS), st.id)
    assert sorted(n.id for n in nodes) == sorted({st.id, snap.id, *[n.id for n in nodes]})
    assert [n.id for n in nodes if n.kind == "station"] == [st.id] and snap.id in {n.id for n in nodes}


# ---- impact ----


def closure(dst):
    """The dependents of ``dst`` found by brute force over every record: the answer impact() must give."""
    found, level = set(), {dst}
    while level:
        nxt = {r.id for r in EXAMPLES if r.id not in found and any(d in refs_of(r) for d in level)}
        found |= nxt
        level = nxt
    return found - {dst}


@pytest.mark.parametrize("cls", [StationSnapshot, Checkpoint, Station, Session, Episode])
def test_impact_lists_every_dependent(meta, cls):
    target = of(cls)
    got = impact(scoped(meta, WS), target.id)
    assert {n.id for n in got} == closure(target.id) != set()
    assert len({n.id for n in got}) == len(got)  # each once
    assert all(n.found and n.depth >= 1 and n.via for n in got)


def test_impact_sees_a_later_change_of_references(meta):
    s = scoped(meta, WS)
    site = of(Site)
    new = meta.put(Station(workspace_id=WS, name="new", site_id=site.id))
    assert new.id in {n.id for n in impact(s, site.id)}
    meta.update(Station, new.id, site_id=None)
    assert new.id not in {n.id for n in impact(s, site.id)}


def test_impact_of_something_nothing_names_is_empty(meta):
    assert impact(scoped(meta, WS), new_id("task")) == []


def test_record_class_by_prefix():
    assert record_class(of(Trial).id) is Trial
    assert record_class("nonsense") is None


# ---- the command ----


def _cli_env(monkeypatch, tmp_path):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_META", "sqlite")
    monkeypatch.delenv("RPLAT_ALLOW_FAKES", raising=False)
    from rplat.platform import Platform

    p = Platform()
    for r in EXAMPLES:
        p.meta.put(r)
    return p


def test_rplat_lineage_prints_the_chain(tmp_path, monkeypatch):
    _cli_env(monkeypatch, tmp_path)
    trial = of(Trial)
    r = CliRunner().invoke(build_app(), ["lineage", trial.id])
    assert r.exit_code == 0, r.output
    for word in ("trial_plan", "checkpoint", "station_snapshot", "via checkpoint_id"):
        assert word in r.output
    j = json.loads(CliRunner().invoke(build_app(), ["lineage", trial.id, "--json"]).output)
    assert j["workspace_id"] == WS and j["nodes"][0]["id"] == trial.id
    assert {"trial_plan", "checkpoint", "station_snapshot"} <= {n["kind"] for n in j["nodes"]}


def test_rplat_lineage_impact_and_errors(tmp_path, monkeypatch):
    _cli_env(monkeypatch, tmp_path)
    snap = of(StationSnapshot)
    r = CliRunner().invoke(build_app(), ["lineage", snap.id, "--impact"])
    assert r.exit_code == 0 and "session" in r.output and "depended on" in r.output
    assert CliRunner().invoke(build_app(), ["lineage", new_id("ck")]).exit_code == 1
    assert CliRunner().invoke(build_app(), ["lineage", snap.id, "--workspace", OTHER]).exit_code == 1
    assert CliRunner().invoke(build_app(), ["lineage", "junk"]).exit_code == 2
    assert CliRunner().invoke(build_app(), ["lineage", snap.id, "--workspace", WS]).exit_code == 0


# ---- speed ----


def test_lineage_over_10000_records_is_fast(tmp_path):
    """Perf: a lineage and an impact query in a SQLite store of 10,000 records. Fails above 200 ms."""
    m = SQLiteStore(str(tmp_path / "big.sqlite"))
    for r in EXAMPLES:
        m.put(r)
    site = of(Site)
    from rplat.schema import Event

    ses, ep = of(Session), of(Episode)
    for i in range(10_000):  # events name a station, session and episode; some name the site as well
        m.put(Event(workspace_id=WS, station_id=ses.station_id, session_id=ses.id, episode_id=ep.id,
                    type="tick", data={"n": i, **({"site_id": site.id} if i % 50 == 0 else {})}))
    s = scoped(m, WS)
    trial = of(Trial)
    t = time.perf_counter()
    chain = lineage(s, trial.id)
    deps = impact(s, site.id)
    took = time.perf_counter() - t
    print(f"lineage + impact over {len(m.all(Event)) + len(EXAMPLES)} records: {took * 1000:.1f} ms")
    assert len(deps) >= 200 and len(chain) > 5
    assert took < 0.2
