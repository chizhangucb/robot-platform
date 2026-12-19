"""The sink every data source writes through: it refuses what is not honest and keeps no half-written session."""

import math
from pathlib import Path

import numpy as np
import pytest
from rplat.adapters.data_source.fake import FakeDataSource
from rplat.data.gate import gate_session
from rplat.data.index import Index
from rplat.data.session import SessionReader
from rplat.data.source_ingest import SinkRefused, Target, abandon, index_and_gate, write_sessions
from rplat.schema import new_id
from rplat.slots import SourceEpisode, SourceFrame

J = ("a", "b", "c")
PROV = {"provenance": "test:sink@1", "license": "mit"}
HZ = 30.0


def target(tmp_path, mode=None):
    return Target(new_id("ws"), new_id("sta"), new_id("snap"), "ab" * 32, tmp_path / "raw", mode)


def ep(n=10, *, role="arm", source="real", control="human", names=None, mutate=None):
    frames = []
    for i in range(n):
        q = np.array([0.01 * i, 0.02 * i, 0.03 * i])
        f = dict(
            time_ns=i * 33_333_333,
            observations={f"{role}/joint_states": q},
            control_source=control,
            action=tuple(q + 0.01),
        )
        if mutate:
            mutate(i, f)
        frames.append(SourceFrame(**f))
    return SourceEpisode(
        source=source,
        frames=tuple(frames),
        action_names=names or tuple(f"{role}/{j}" for j in J),
        task="t",
        rights={"license": "mit", "origin": "test"},
    )


def run(tmp_path, episodes, **kw):
    return write_sessions(episodes, target(tmp_path), PROV, nominal_hz=HZ, **kw)


def test_an_honest_episode_is_written_sealed_and_passes_the_gate(tmp_path):
    (w,) = run(tmp_path, [ep()])
    r = SessionReader(w.path)
    assert r.sealed and r.meta.mode == "teleop" and w.frames == 10
    assert gate_session(w.path).passed
    abandon([w])


def test_a_sim_episode_makes_a_sim_session_unless_the_mode_is_given(tmp_path):
    (w,) = run(tmp_path, [ep(source="sim")])
    assert SessionReader(w.path).meta.mode == "sim"
    (w2,) = write_sessions([ep()], target(tmp_path, "watch"), PROV, nominal_hz=HZ)
    assert SessionReader(w2.path).meta.mode == "watch"
    abandon([w, w2])


@pytest.mark.parametrize(
    "what,mutate",
    [
        ("non-finite", lambda i, f: f.update(action=(float("nan"), 0.0, 0.0)) if i == 4 else None),
        ("non-finite", lambda i, f: f.update(action=(0.0, math.inf, 0.0)) if i == 4 else None),
        (
            "non-finite",
            lambda i, f: (
                f["observations"].update({"arm/joint_states": np.array([0.0, float("nan"), 0.0])}) if i == 4 else None
            ),
        ),
        ("shape", lambda i, f: f.update(action=(0.0, 0.0)) if i == 4 else None),
        ("shape", lambda i, f: f["observations"].update({"arm/joint_states": np.zeros(4)}) if i == 4 else None),
        ("shape", lambda i, f: f["observations"].update({"arm/joint_states": np.zeros((3, 1))}) if i == 4 else None),
        ("no action", lambda i, f: f.update(action=None) if i == 4 else None),
        ("no arm/joint_states", lambda i, f: f.update(observations={}) if i == 4 else None),
        ("unknown control source", lambda i, f: f.update(control_source="hand") if i == 4 else None),
        ("does not rise", lambda i, f: f.update(time_ns=3 * 33_333_333) if i == 4 else None),
        ("does not rise", lambda i, f: f.update(time_ns=0) if i == 4 else None),
        ("bad time", lambda i, f: f.update(time_ns=-5) if i == 0 else None),
    ],
)
def test_a_bad_frame_is_refused_before_anything_is_written(tmp_path, what, mutate):
    with pytest.raises(SinkRefused, match=what):
        run(tmp_path, [ep(mutate=mutate)])
    assert not list((tmp_path / "raw").glob("*"))


def test_bad_episode_shapes_are_refused(tmp_path):
    with pytest.raises(SinkRefused, match="at least two"):
        run(tmp_path, [ep(1)])
    with pytest.raises(SinkRefused, match="unknown episode source"):
        run(tmp_path, [ep(source="dream")])
    with pytest.raises(SinkRefused, match="repeated action names"):
        run(tmp_path, [ep(names=("arm/a", "arm/a", "arm/c"))])
    with pytest.raises(SinkRefused, match="action names must all be"):
        run(tmp_path, [ep(names=("other/a", "other/b", "other/c"))])
    with pytest.raises(SinkRefused, match="no action names"):
        run(tmp_path, [SourceEpisode("real", ep().frames, ())])


def test_joint_order_that_changes_between_episodes_is_refused(tmp_path):
    other = ep(names=("arm/c", "arm/b", "arm/a"))
    with pytest.raises(SinkRefused, match="joint order differs"):
        run(tmp_path, [ep(), other])


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"nominal_hz": 0}, "rate"),
        ({"nominal_hz": float("nan")}, "rate"),
        ({"nominal_hz": -1}, "rate"),
        ({"group": "tree"}, "group"),
    ],
)
def test_bad_settings_are_refused(tmp_path, kw, match):
    args = {"nominal_hz": HZ, "group": "episode"} | kw
    with pytest.raises((SinkRefused, ValueError), match=match):
        write_sessions([ep()], target(tmp_path), PROV, **args)


def test_provenance_is_required_and_the_mode_must_be_known(tmp_path):
    with pytest.raises(SinkRefused, match="provenance"):
        write_sessions([ep()], target(tmp_path), {"license": "mit"}, nominal_hz=HZ)
    with pytest.raises(SinkRefused, match="mode"):
        write_sessions([ep()], target(tmp_path, "dreaming"), PROV, nominal_hz=HZ)


def test_a_write_that_fails_leaves_no_session_file(tmp_path, monkeypatch):
    from rplat.data import session

    real = session.SessionWriter.joint_states
    calls = []

    def boom(self, *a, **k):
        calls.append(1)
        if len(calls) == 5:
            raise OSError("disk full")
        return real(self, *a, **k)

    monkeypatch.setattr(session.SessionWriter, "joint_states", boom)
    with pytest.raises(OSError):
        run(tmp_path, [ep()])
    assert not list((tmp_path / "raw").glob("*"))


def test_the_last_sample_falls_at_the_import_time_and_write_time_equals_capture_time(tmp_path):
    now = 1_900_000_000_000_000_000
    (w,) = run(tmp_path, [ep(31)], now_ns=lambda: now)
    r = SessionReader(w.path)
    last = max(m.log_time_ns for m in r.messages(["/arm/arm/joint_states"]))
    assert last == now and r.meta.started_at_ns == now - 30 * 33_333_333
    assert all(m.write_time_ns == m.log_time_ns for m in r.messages(["/arm/arm/joint_states"]))
    (ev,) = [e for e in r.events() if e["type"] == "source_import"]
    assert ev["data"]["imported_at_ns"] == now and ev["data"]["provenance"] == "test:sink@1"
    abandon([w])


def test_the_fake_source_goes_through_the_same_sink(tmp_path):
    ws = run(tmp_path, FakeDataSource(count=3).episodes(9))
    assert len(ws) == 3 and all(gate_session(w.path).passed for w in ws)
    abandon(ws)


def test_the_dataset_group_keeps_episodes_apart_in_time(tmp_path):
    (w,) = run(tmp_path, [ep(10), ep(12)], group="dataset")
    r = SessionReader(w.path)
    assert len(w.episode_ids) == 2 and w.frames == 22 and gate_session(w.path).passed
    spans = sorted((e["log_time_ns"], e["type"]) for e in r.events() if e["type"] in ("episode_start", "episode_end"))
    assert [t for _, t in spans] == ["episode_start", "episode_end", "episode_start", "episode_end"]
    assert spans[1][0] < spans[2][0]
    abandon([w])


def test_index_and_gate_flags_a_failing_episode_and_leaves_the_file_alone(tmp_path):
    def freeze(i, f):  # a state that never changes while the action runs away: a frozen driver
        f["observations"] = {"arm/joint_states": np.zeros(3)}
        f["action"] = tuple(np.array([0.5 * i] * 3))

    (w,) = run(tmp_path, [ep(40, mutate=freeze)])
    before = Path(w.path).read_bytes()
    idx = Index(tmp_path / "idx")
    r = index_and_gate(w, idx)
    assert not r.gate_passed and r.flagged == w.episode_ids
    assert "invalid" in idx.episode(w.episode_ids[0]).validity_flags
    assert Path(w.path).read_bytes() == before
