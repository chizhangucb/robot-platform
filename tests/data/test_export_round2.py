"""C05 round 2 for exports: permissions read again after the export is visible, interior timing drift, and
refusals that name the captured episode. Each test here failed on c91c31d."""
import json

import numpy as np
import pytest
from data_helpers import Clock, new_meta
from dataset_helpers import JOINTS, World
from export_helpers import ALL, allow, pattern_specs, revision, side_door_license

from rplat.data.export import ExportRefused, base, export_revision
from rplat.data.export.base import export_decision
from rplat.data.session import SessionWriter
from rplat.schema import Episode, Event, new_id


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def _narrow(store, ep_id, change):
    ep = store.get(Episode, ep_id)
    if change == "narrow":
        store.update(Episode, ep_id, allowed_exports=())
    else:
        store.update(Episode, ep_id, rights=ep.rights.model_copy(
            update={"license": "" if change == "blank" else "unknown"}))


def _cancelled(world):
    return world.ds.meta.find(Event, type="dataset_export_cancelled")


# ---------------------------------------------------------------- P1-c: a permission revoked during the job


@pytest.mark.parametrize("fmt", ALL)
@pytest.mark.parametrize("change", ["narrow", "blank", "unknown"])
def test_a_permission_revoked_while_the_event_is_written_retracts_the_export(world, tmp_path, monkeypatch, fmt,
                                                                             change):
    """Probe: the meta copy is narrowed (or its license blanked or set to unknown) by another process while the
    export's event is written. The export used to publish anyway in all three formats."""
    rev, ids = revision(world, pattern_specs(1))
    world.ds.mirror([world.ds.episode(ids[0])])  # the meta copy another process edits
    real, other = world.ds.meta.put, world.ds.meta.reopen()

    def put(rec):
        if isinstance(rec, Event) and rec.type == "dataset_exported":
            _narrow(other, ids[0], change)
        return real(rec)

    monkeypatch.setattr(world.ds.meta, "put", put)
    with pytest.raises(ExportRefused, match=ids[0]):
        export_revision(world.ds, rev, fmt, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not [p for p in tmp_path.iterdir() if ".partial-" in p.name]
    gone = _cancelled(world)
    assert len(gone) == 1 and ids[0] in gone[0].data["cancelled"]
    assert world.ds.meta.find(Event, type="dataset_exported") == []
    assert not export_decision(world.ds, ids[0], fmt)["allowed"]


@pytest.mark.parametrize("fmt", ALL)
def test_a_license_set_to_unknown_in_the_index_during_the_rename_retracts_the_export(world, tmp_path, monkeypatch,
                                                                                    fmt):
    rev, ids = revision(world, pattern_specs(1))
    real = base.os.replace
    calls = []

    def replace(src, dst):
        calls.append(1)
        if len(calls) == 1:  # the rename that makes it visible
            side_door_license(world.index, ids[0], "unknown")  # B12 refuses an unclear licence through add_label
        return real(src, dst)

    monkeypatch.setattr(base.os, "replace", replace)
    with pytest.raises(ExportRefused, match="rights are unknown"):
        export_revision(world.ds, rev, fmt, tmp_path / "out")
    assert not (tmp_path / "out").exists() and len(_cancelled(world)) == 1


def test_any_change_to_the_bound_permissions_retracts_the_export(world, tmp_path, monkeypatch):
    """Even one that still allows this format: the manifest would no longer say what the permissions are."""
    rev, ids = revision(world, pattern_specs(1), formats=("lerobot",))
    real = world.ds.meta.put

    def put(rec):
        if isinstance(rec, Event) and rec.type == "dataset_exported":
            world.index.add_label(ids[0], "allowed_export", "gr00t")
        return real(rec)

    monkeypatch.setattr(world.ds.meta, "put", put)
    with pytest.raises(ExportRefused, match="permissions changed"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_manifest_binds_the_permission_snapshot_of_every_copy(world, tmp_path):
    rev, ids = revision(world, pattern_specs(2))
    world.ds.mirror([world.ds.episode(ids[0])])
    export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    m = json.loads((tmp_path / "out" / base.MANIFEST).read_text())
    snap = m["permission_snapshot"]["episodes"]
    assert set(snap) == set(ids)
    first = snap[ids[0]][0]["permissions"]
    assert set(first) == {"index", "meta"}
    for store in ("index", "meta"):
        assert first[store]["license"] == "internal" and first[store]["allowed_exports"] == sorted(ALL)
    assert "index" in snap[ids[1]][0]["permissions"]


# ---------------------------------------------------------------- P2-b: drift inside a piece


def _drifting_session(world, steps):
    clock = Clock()
    meta = new_meta(workspace_id=new_id("ws"), station_id=new_id("sta"), started_at_ns=clock.t)
    path = world.home / "s.mcap"
    world.home.mkdir(parents=True, exist_ok=True)
    sw = SessionWriter(path, meta, clock_ns=clock)
    sw.add_arm("follower", JOINTS, 30)
    ep = new_id("ep")
    sw.begin_episode(ep, t_ns=clock.t, source="sim")
    for i, dt in enumerate(steps):
        t = clock.tick(dt)
        pos = [i * 0.01] * 3
        sw.joint_states("follower", t, pos, [0.0] * 3)
        sw.action_commanded("follower", t, pos)
        sw.action_applied("follower", t + 1000, pos)
        sw.control_step("follower", t, i, control_source="human", takeover_phase="autonomous",
                        applied_time_ns=t + 1000)
    sw.end_episode(t_ns=clock.t)
    sw.close()
    world.index.ingest(path)
    world.ds.paths[meta.session_id] = path
    world.ds.refresh()
    allow(world, [ep])
    return ep, world.revise([{"step": "curate"}]).revision


def test_slow_steps_then_fast_ones_are_refused_though_the_ends_agree(world, tmp_path):
    """Probe: interior drift of 126.7 ms with 10 ms at the end exported anyway. Since CHI-1014 the station-grid rule
    (``rplat.data.timing``) refuses it first, on the raw control steps, once it is two periods off its grid."""
    ep, rev = _drifting_session(world, [33_000_000] + [46_000_000] * 10 + [20_000_000] * 10 + [33_000_000] * 10)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    msg = str(e.value)
    assert f"episode {ep}: arm follower: step 6 is +76.0 ms off the stated grid kept since step 0" in msg
    assert not (tmp_path / "out").exists()


def _piece(t):
    n = len(t)
    z = np.zeros((n, 1), np.float32)
    return base.EpisodeData("ep_x", "ses_x", "t", np.array(t, dtype=np.int64), z, z, z, np.zeros((n, 1), bool),
                            np.empty((n, 1), object), np.empty((n, 1), object), np.arange(n).reshape(n, 1))


def test_every_frame_is_checked_not_only_the_ends():
    period = 1e9 / 30
    t = [round(i * period) for i in range(31)]
    for i, off in zip(range(13, 18), (0.4, 0.8, 1.2, 0.8, 0.4)):  # a bulge mid-piece, every step under 1.5 periods
        t[i] += round(off * period)
    with pytest.raises(ExportRefused, match=r"step 15 .*drifts \+40\.0 ms"):
        base.split_at_gaps(_piece(t), 30, [])


def test_jitter_within_a_period_passes():
    period = 1e9 / 30
    rng = np.random.default_rng(0)
    t = [round(i * period + rng.uniform(-0.2, 0.2) * period) for i in range(300)]
    assert len(base.split_at_gaps(_piece(t), 30, [])) == 1


# ---------------------------------------------------------------- Low: the refusal names the captured episode


def test_a_refused_derived_episode_is_named_by_its_captured_episode_too(world, tmp_path):
    ids = world.add(pattern_specs(1), name="s0")
    allow(world, ids, ("lerobot",))
    rev = world.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision
    derived = rev.episode_ids[0]
    assert derived != ids[0]
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "gr00t", tmp_path / "out")
    assert f"captured episode {ids[0]} (as derived episode {derived})" in str(e.value)


def test_a_source_named_only_by_the_meta_copy_binds_the_export(world, tmp_path):
    """Grok self-check: the index copy has no source, the meta copy names one that allows nothing. Every copy's
    source is a source: refused."""
    rev, ids = revision(world, pattern_specs(1), formats=("lerobot",))
    other = world.add(pattern_specs(1), name="forbidden")
    world.ds.meta.update(Episode, ids[0], derived_from=other[0])
    d = export_decision(world.ds, ids[0], "lerobot")
    assert not d["allowed"] and other[0] in [c["episode_id"] for c in d["chain"]]
    with pytest.raises(ExportRefused, match=other[0]):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")


def test_a_flagged_source_named_only_by_the_meta_copy_refuses_use(world):
    from rplat.data.revision import use_problem

    rev, ids = revision(world, pattern_specs(1))
    other = world.add(pattern_specs(1), name="flagged")
    world.index.add_label(other[0], "validity_flag", "invalid")
    world.ds.meta.update(Episode, ids[0], derived_from=other[0])
    assert "flagged invalid" in use_problem(world.ds, rev, ids[0])
