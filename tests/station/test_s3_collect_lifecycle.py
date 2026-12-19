"""S3: a collect's session lifecycle on every path, Ctrl-C included (CHI-1004, CHI-990, CHI-992, CHI-1002, CHI-980).

Every interrupt here is a real SIGINT sent to this process (``os.kill``) at a named point of a sim6 collect in sim
time, as the round 3 live lane's probes did (r3_sigint_points.py). Each test failed on 400b1db (main) unless its
docstring says it is a guard.
"""

import hashlib
import os
import signal
import threading
import time
from pathlib import Path

import pytest
from mcap.reader import make_reader
from mcap.stream_reader import StreamReader

from rplat.data.index import Index
from rplat.data.session import SessionMeta, SessionReader, SessionWriter
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import StationSnapshot, new_id
from rplat.station import loop as L
from rplat.station import snapshot as snap
from rplat.station.collect import collect_sim_session
from rplat.station.discovery import SimStation, SimWiring
from rplat.station.loop import (
    FILE_DROPPED,
    FILE_FAILED,
    FILE_INDEXED,
    FILE_NOT_INDEXED,
    FILE_NOT_WHOLE,
    FILE_UNCHECKED,
    FILE_UNSEALED,
    Ended,
    SessionInterrupted,
    file_state_of,
    index_pending,
    run_sim_session,
)

WS = snap.LOCAL_WORKSPACE_ID


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def collect(p, **kw):
    args = dict(
        teleop="scripted_expert",
        episodes=1,
        episode_s=0.4,
        workspace_id=WS,
        allow_fakes=True,
        sim_time=True,
        threaded=False,
    )
    return collect_sim_session(p, SimWiring(control_hz=30.0), **{**args, **kw})


def sigint(where):
    """A real SIGINT to this process, as Ctrl-C sends it."""
    sigint.at.append(where)
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(0.005)  # delivered here unless held


sigint.at = []


def interrupted_collect(p, **kw):
    with pytest.raises(SessionInterrupted) as got:
        collect(p, **kw)
    return got.value.result


def files(p):
    folder = p.home / "sessions"
    return sorted(folder.glob("*.mcap")) if folder.exists() else []


# ---------------------------------------------------------------- CHI-1004: Ctrl-C at every point says what happened


def test_a_ctrl_c_while_the_sealed_file_is_read_back_is_reported_and_the_session_is_still_indexed(
    tmp_path, monkeypatch
):
    """Live lane: Ctrl-C while ``end_session`` read the sealed file back exited 130 with no word about the session
    (the CLI said 'interrupted before the session started'). Now the read-back runs to its end, the session is
    indexed, and the interrupt comes out as ``SessionInterrupted`` naming the file and its state."""
    p = Platform.ephemeral(tmp_path / "home")
    real = L.recording_problem
    sent = []

    def recording_problem(path):
        if not sent and path.name.startswith("ses_") and L.file_sealed(path):
            sent.append(path)
            sigint("recording_problem in end_session")
        return real(path)

    monkeypatch.setattr(L, "recording_problem", recording_problem)
    out = interrupted_collect(p)
    assert sent, "the SIGINT was never sent"
    assert out.file_state == FILE_INDEXED, out.file_state
    assert [s.id for s in Index(p.home / "index").sessions()] == [out.session_id]
    assert "failed" not in (out.stopped or "")


@pytest.mark.parametrize("point", ["setup_entry", "inside_setup", "before_the_first_episode", "warm_up"])
def test_a_ctrl_c_before_the_first_episode_keeps_no_session_file_and_indexes_nothing(tmp_path, monkeypatch, point):
    """Live lane: Ctrl-C during setup sealed and indexed a 0-episode session whose gate failed. Nothing moved and
    nothing of a run was recorded: the file is removed, nothing is indexed, nothing is stored, the run says so, and
    the next collect's catch-up has nothing to say about it."""
    p = Platform.ephemeral(tmp_path / "home")
    if point == "setup_entry":
        real = L.ControlLoop.setup

        def setup(self):
            sigint(point)
            return real(self)

        monkeypatch.setattr(L.ControlLoop, "setup", setup)
    elif point == "inside_setup":
        real = SessionWriter.add_camera

        def add_camera(self, *a, **kw):
            sigint(point)
            return real(self, *a, **kw)

        monkeypatch.setattr(SessionWriter, "add_camera", add_camera)
    elif point == "before_the_first_episode":
        real = L.ControlLoop.run_episode

        def run_episode(self, *a, **kw):
            sigint(point)
            return real(self, *a, **kw)

        monkeypatch.setattr(L.ControlLoop, "run_episode", run_episode)
    else:  # the first episode's warm-up: a policy call on an unrecorded reading, before System 0 is asked to arm
        real = L.ControlLoop._warm_up

        def warm_up(self, index):
            sigint(point)
            return real(self, index)

        monkeypatch.setattr(L.ControlLoop, "_warm_up", warm_up)
    out = interrupted_collect(p)
    monkeypatch.undo()
    assert out.file_state == FILE_DROPPED and not out.episodes
    assert not os.path.exists(out.path) and files(p) == []
    assert Index(p.home / "index").sessions() == [] and p.blob.list("sessions/") == []
    reset_stations()  # a new process: the Ctrl-C's stop latch is this one's
    nxt = collect(p)
    assert nxt.catch_up_skipped == [] and nxt.caught_up == [] and nxt.file_state == FILE_INDEXED


def test_a_run_its_latched_system_0_refuses_keeps_no_session_file(tmp_path, monkeypatch):
    """A Ctrl-C in the warm-up latches System 0; a run on it in the same process is refused at the motion gate before
    anything moves. It says so, and keeps no file (on main: a 0-episode session, sealed and indexed)."""
    p = Platform.ephemeral(tmp_path / "home")
    real = L.ControlLoop._warm_up

    def warm_up(self, index):
        sigint("warm-up")
        return real(self, index)

    monkeypatch.setattr(L.ControlLoop, "_warm_up", warm_up)
    interrupted_collect(p)
    monkeypatch.undo()
    out = collect(p)
    assert "stop latch is set" in out.stopped and out.file_state == FILE_DROPPED
    assert files(p) == [] and Index(p.home / "index").sessions() == []


@pytest.mark.parametrize("how", ["torque_on_fails", "pose_after_torque", "ctrl_c_in_torque_on"])
def test_a_start_that_turned_torque_on_and_then_failed_keeps_its_file(tmp_path, monkeypatch, how):
    """Round 1: a start that turned torque on and then failed (a bus error, or a pose problem on the reading after
    torque on) gives no motion event, so its file was dropped with its stop latch. Past the gate it is a motion
    attempt: the file is kept."""
    from rplat.adapters.robot.sim6 import Sim6Arm
    from rplat.safety.system0 import System0

    p = Platform.ephemeral(tmp_path / "home")
    monkeypatch.setattr(Sim6Arm, "CAPABILITIES", Sim6Arm.CAPABILITIES | {"torque_control"})
    torque = []

    def set_torque(self, on):
        torque.append(on)
        if how == "torque_on_fails":
            raise RuntimeError("probe: bus error after torque on")
        if how == "ctrl_c_in_torque_on" and on:
            os.kill(os.getpid(), signal.SIGINT)  # a real Ctrl-C while torque comes on: latches, then interrupts
            time.sleep(0.2)

    monkeypatch.setattr(Sim6Arm, "set_torque", set_torque, raising=False)
    if how == "pose_after_torque":
        real = System0._read_pose

        def read_pose(self):
            q, problems = real(self)
            return (q, ["probe: the arm moved as torque came on"]) if torque else (q, problems)

        monkeypatch.setattr(System0, "_read_pose", read_pose)
    try:
        out = collect(p)  # a refused start may end the run as stopped, or raise: either way the file is the point
    except BaseException as e:  # noqa: BLE001 - a Ctrl-C included
        out = e
    assert torque[:1] == [True], (torque, out)
    (f,) = files(p)  # kept, with the hold System 0 recorded
    assert any(e["type"] == "stop_latch" for e in SessionReader(f).events())


def test_rplat_run_stopped_before_its_first_episode_keeps_no_session_file_either(tmp_path, monkeypatch):
    """The same rule for ``rplat run`` (``run_sim_session`` shares ``end_session``)."""
    p = Platform.ephemeral(tmp_path / "home")
    real = L.ControlLoop.setup

    def setup(self):
        sigint("run setup")
        return real(self)

    monkeypatch.setattr(L.ControlLoop, "setup", setup)
    with pytest.raises(SessionInterrupted) as got:
        run_sim_session(
            p,
            SimWiring(control_hz=30.0),
            episodes=1,
            workspace_id=WS,
            policy_name="scripted",
            episode_s=0.3,
            sim_time=True,
            threaded=False,
            allow_fakes=True,
        )
    out = got.value.result
    assert out.file_state == FILE_DROPPED and files(p) == [] and Index(p.home / "index").sessions() == []


@pytest.mark.parametrize("point", ["armed", "second_tick"])
def test_a_file_of_a_motion_attempt_is_never_dropped(tmp_path, monkeypatch, point):
    """Guard: a Ctrl-C once System 0 was asked to arm (right as it arms, or after its first arm writes) keeps the
    file, sealed and indexed: it records a motion attempt."""
    from rplat.safety import System0

    p = Platform.ephemeral(tmp_path / "home")
    if point == "armed":
        real_start = System0.start

        def start(self, *a, **kw):
            got = real_start(self, *a, **kw)
            sigint("System0.start returned")
            return got

        monkeypatch.setattr(System0, "start", start)
    else:
        real = L.ControlLoop._tick
        n = []

        def tick(self, *a, **kw):
            n.append(1)
            if len(n) == 2:
                sigint("second tick")
            return real(self, *a, **kw)

        monkeypatch.setattr(L.ControlLoop, "_tick", tick)
    out = interrupted_collect(p)
    assert out.file_state == FILE_INDEXED and os.path.exists(out.path)


def test_a_ctrl_c_while_closing_the_loop_is_reported_as_saved_not_as_a_failed_close(tmp_path, monkeypatch):
    """Live lane: after Ctrl-C during close, stdout said 'closing the loop failed: KeyboardInterrupt' though the
    file was sealed and indexed. An interrupt is no failure of a step: the run says it was interrupted while
    ending, and the file state says the session is sealed and indexed."""
    from rplat.station import executor as E

    p = Platform.ephemeral(tmp_path / "home")
    real = E.ChunkExecutor.close

    def close(self, *a, **kw):
        sigint("ChunkExecutor.close")
        return real(self, *a, **kw)

    monkeypatch.setattr(E.ChunkExecutor, "close", close)
    out = interrupted_collect(p)
    assert out.file_state == FILE_INDEXED
    assert "failed" not in out.stopped and "interrupted while ending the run" in out.stopped, out.stopped
    assert out.committed == 1 and out.gate_passed is True


def test_the_file_state_says_sealed_only_for_a_file_read_back_sealed():
    """Wording: a file left unsealed is never called sealed, a sealed file that is not whole is never called
    'left unsealed', and a file whose read-back was cut short claims nothing."""
    assert file_state_of(Ended(None, False, False, [], None)) == FILE_UNSEALED
    assert file_state_of(Ended(None, False, False, [], None, left_unsealed="a write failed")) == FILE_FAILED
    assert file_state_of(Ended(None, True, False, [], None)) == FILE_NOT_WHOLE
    assert file_state_of(Ended(None, True, True, [], None)) == FILE_NOT_INDEXED
    assert file_state_of(Ended(None, False, False, [], None, unchecked=True)) == FILE_UNCHECKED
    assert FILE_UNSEALED.startswith("unsealed") and FILE_FAILED.endswith("left unsealed for recover_unsealed)")
    assert FILE_NOT_WHOLE.startswith("sealed,") and "unsealed" not in FILE_NOT_WHOLE


def test_an_interrupt_that_is_no_signal_twice_in_the_read_back_claims_nothing_and_indexes_nothing(
    tmp_path, monkeypatch
):
    """A KeyboardInterrupt raised from inside the read-back (no signal, so not held) gets one more try; cut short
    twice, the run claims nothing about the file and does not index it; the next collect's catch-up does."""
    p = Platform.ephemeral(tmp_path / "home")
    real = L.recording_problem
    n = []

    def recording_problem(path):
        if path.name.startswith("ses_") and len(n) < 2:
            n.append(1)
            raise KeyboardInterrupt()
        return real(path)

    monkeypatch.setattr(L, "recording_problem", recording_problem)
    out = interrupted_collect(p)
    monkeypatch.undo()
    assert out.file_state == FILE_UNCHECKED and Index(p.home / "index").sessions() == []
    nxt = collect(p)
    assert nxt.caught_up == [out.session_id]


def test_a_ctrl_c_inside_one_message_write_leaves_summary_counts_that_match_the_messages(tmp_path, monkeypatch):
    """Guard (already holds on main: every session write runs held since A07 round 5). A real SIGINT inside the
    MCAP library's add of one message, mid episode: the write finishes first, the file is sealed and indexed, and
    the summary's message counts (total and per channel) match the messages in the file."""
    from rplat.adapters.mcap_io import FileWriter

    p = Platform.ephemeral(tmp_path / "home")
    real = FileWriter.add
    n = []

    def add(self, *a, **kw):
        n.append(1)
        if len(n) == 400:
            sigint("FileWriter.add #400")
        return real(self, *a, **kw)

    monkeypatch.setattr(FileWriter, "add", add)
    out = interrupted_collect(p, episode_s=2.0)
    assert out.file_state == FILE_INDEXED
    with open(out.path, "rb") as f:
        stats = make_reader(f).get_summary().statistics
    counts: dict[int, int] = {}
    with open(out.path, "rb") as f:
        for rec in StreamReader(f, emit_chunks=False).records:
            if type(rec).__name__ == "Message":
                counts[rec.channel_id] = counts.get(rec.channel_id, 0) + 1
    assert stats.message_count == sum(counts.values())
    assert {k: v for k, v in stats.channel_message_counts.items() if v} == counts


# ---------------------------------------------------------------- CHI-990: catch-up keeps outcomes and labels


@pytest.mark.parametrize("point", ["index", "store"])
def test_a_ctrl_c_before_indexing_then_catch_up_rebuilds_the_outcome_and_the_teleop_label(tmp_path, monkeypatch, point):
    """Codex: after Ctrl-C before indexing, the next collect caught the session up with outcome unknown and no
    teleop label, though ``outcome_evidence`` in the file said what happened. Catch-up now rebuilds both from the
    file (and puts the file in the blob store first, ``point`` store: the Ctrl-C came during the put)."""
    p = Platform.ephemeral(tmp_path / "home")
    if point == "index":
        real = Index.ingest

        def ingest(self, *a, **kw):
            sigint("Index.ingest")
            return real(self, *a, **kw)

        monkeypatch.setattr(Index, "ingest", ingest)
    else:
        real = p.blob.put

        def put(key, data):
            if key.startswith("sessions/"):
                sigint("blob put")
            return real(key, data)

        monkeypatch.setattr(p.blob, "put", put)
    first = interrupted_collect(p, episode_s=3.0, seed=3)
    monkeypatch.undo()
    assert first.file_state == FILE_NOT_INDEXED and Index(p.home / "index").sessions() == []
    assert first.stopped.startswith("interrupted while storing, indexing or labelling the session"), first.stopped
    ends = [e for e in SessionReader(first.path).events() if e["type"] == "episode_end"]
    want = ends[0]["data"]["outcome_evidence"]["outcome"]
    assert want in ("success", "failure")

    nxt = collect(p)
    assert first.session_id in nxt.caught_up and nxt.catch_up_skipped == []
    idx = Index(p.home / "index")
    (ep,) = idx.episodes(first.session_id)
    assert ep.outcome == want
    labels = [(r["key"], r["value"]) for r in idx.rows("label") if r["episode_id"] == ep.id]
    assert ("label", "teleop:scripted_expert") in labels and ("outcome", want) in labels
    key = f"sessions/{os.path.basename(first.path)}"
    with open(first.path, "rb") as f:
        assert p.blob.get(key) == f.read()


def test_catch_up_never_adds_a_label_twice_nor_overrides_a_decided_outcome(tmp_path):
    """Guard for ``restore_labels``: run again on an episode already labelled (and an outcome a person changed),
    it adds nothing."""
    p = Platform.ephemeral(tmp_path / "home")
    out = collect(p)
    idx = Index(p.home / "index")
    (ep,) = idx.episodes(out.session_id)
    other = "failure" if ep.outcome == "success" else "success"
    idx.set_outcome(ep.id, other)
    before = idx.rows("label")
    built = L.index_session(p, out.path)
    assert L.restore_labels(idx, out.path, built, built.session.raw_sha256) == []
    assert idx.rows("label") == before and idx.episode(ep.id).outcome == other


def test_a_person_s_outcome_set_during_a_catch_up_is_never_overridden(tmp_path, monkeypatch):
    """Self-check (check then act): a person sets the outcome right after the catch-up read the labels. The catch-up
    holds the index lock from its read to its last write, so the person's write lands after it, and wins."""
    p = Platform.ephemeral(tmp_path / "home")
    real_ingest = Index.ingest

    def ingest(self, *a, **kw):
        sigint("Index.ingest")
        return real_ingest(self, *a, **kw)

    monkeypatch.setattr(Index, "ingest", ingest)
    first = interrupted_collect(p, episode_s=3.0, seed=3)
    monkeypatch.undo()
    built = L.index_session(p, first.path)
    (ep,) = built.episodes
    evidence = next(e for e in SessionReader(first.path).events() if e["type"] == "episode_end")["data"][
        "outcome_evidence"
    ]["outcome"]
    person = "failure" if evidence == "success" else "success"
    idx = Index(p.home / "index")
    real_rows = Index.rows
    done = threading.Event()

    def rows(self, table, *a, **kw):
        got = real_rows(self, table, *a, **kw)
        if table == "label" and self is idx and not done.is_set():
            t = threading.Thread(target=lambda: (Index(p.home / "index").set_outcome(ep.id, person), done.set()))
            t.start()
            done.wait(0.5)  # without the lock the person's write lands here, between the read and the write
        return got

    monkeypatch.setattr(Index, "rows", rows)
    assert L.restore_labels(idx, first.path, built, built.session.raw_sha256) == []
    assert done.wait(10)
    monkeypatch.undo()
    assert Index(p.home / "index").episode(ep.id).outcome == person


def test_a_ctrl_c_while_labelling_still_leaves_every_label(tmp_path, monkeypatch):
    """Grok self-check: a Ctrl-C while the run labelled its indexed episodes left them unlabelled, and a catch-up
    skips an indexed file. The labelling now runs with stop signals held: the Ctrl-C waits for the last label."""
    from rplat.station import collect as C

    p = Platform.ephemeral(tmp_path / "home")
    real = C.attach_label
    sent = []

    def attach_label(*a, **kw):
        if not sent:
            sent.append(1)
            sigint("first label")
        return real(*a, **kw)

    monkeypatch.setattr(C, "attach_label", attach_label)
    out = interrupted_collect(p, episode_s=3.0, seed=3)
    assert sent and out.file_state == FILE_INDEXED
    (ep,) = Index(p.home / "index").episodes(out.session_id)
    labels = [(r["key"], r["value"]) for r in Index(p.home / "index").rows("label") if r["episode_id"] == ep.id]
    assert ("label", "teleop:scripted_expert") in labels and any(k == "outcome" for k, _ in labels), labels


# ---------------------------------------------------------------- round 1: the index-to-label window


def label_rows(p, episode_id):
    return [(r["key"], r["value"]) for r in Index(p.home / "index").rows("label") if r["episode_id"] == episode_id]


def test_an_interrupt_right_after_the_index_committed_says_indexed_and_names_the_blob_key(tmp_path, monkeypatch):
    """Round 1: an interrupt that lands after the index committed (here: as ``index_session`` returns) was reported
    as 'sealed, not indexed' with no blob key. The state is read from the index: indexed; the stored key is named."""
    p = Platform.ephemeral(tmp_path / "home")
    real = L.index_session

    def index_then_cut(*a, **kw):
        real(*a, **kw)
        raise KeyboardInterrupt("probe: cut right after the index committed")

    monkeypatch.setattr(L, "index_session", index_then_cut)
    out = interrupted_collect(p, episode_s=3.0, seed=3)
    assert out.file_state == FILE_INDEXED, out.file_state
    assert out.blob_key == f"sessions/{os.path.basename(out.path)}" and p.blob.exists(out.blob_key)


@pytest.mark.parametrize("person", [False, True])
def test_catch_up_labels_an_indexed_session_whose_run_was_cut_before_its_labels(tmp_path, monkeypatch, person):
    """Round 1 (Codex): a run cut between its indexing and its labels left an indexed session no catch-up ever
    labelled. The next catch-up restores them from the file, and never overrides an outcome a person set meanwhile."""
    from rplat.station import collect as C

    p = Platform.ephemeral(tmp_path / "home")

    def cut(*a, **kw):
        raise KeyboardInterrupt("probe: cut before the labels")

    monkeypatch.setattr(C, "_label_and_map", cut)
    first = interrupted_collect(p, episode_s=3.0, seed=3)
    monkeypatch.undo()
    assert first.file_state == FILE_INDEXED
    (ep,) = Index(p.home / "index").episodes(first.session_id)
    assert label_rows(p, ep.id) == []
    evidence = next(e for e in SessionReader(first.path).events() if e["type"] == "episode_end")["data"][
        "outcome_evidence"
    ]["outcome"]
    want = evidence
    if person:
        want = "failure" if evidence == "success" else "success"
        Index(p.home / "index").set_outcome(ep.id, want)
    report: list[str] = []
    index_pending(p, report)
    rows = label_rows(p, ep.id)
    assert ("label", "teleop:scripted_expert") in rows and Index(p.home / "index").episode(ep.id).outcome == want
    assert [k for k, _ in rows].count("outcome") == 1 and report == [], (rows, report)
    index_pending(p, report)
    assert label_rows(p, ep.id) == rows  # labelled now: nothing added again


def test_catch_up_never_reads_the_file_of_a_session_already_labelled(tmp_path, monkeypatch):
    """Guard: the repair reads a session file only for a session the index shows unlabelled."""
    p = Platform.ephemeral(tmp_path / "home")
    collect(p)
    calls = []
    monkeypatch.setattr(L, "restore_labels", lambda *a, **kw: calls.append(a) or [])
    index_pending(p, [])
    assert calls == []
    # an episode with no outcome evidence and no teleop adapter has nothing to restore: never read, every catch-up
    end = {"type": "episode_end", "episode_id": "ep_a", "data": {"episode_id": "ep_a"}}
    assert L.labels_to_restore([end], ["ep_a"], {}) == {}
    load = {"type": "teleop_load", "episode_id": None, "data": {"adapter": "teleop_scripted_expert"}}
    assert L.labels_to_restore([end, load], ["ep_a"], {}) == {"ep_a": [("label", "teleop:scripted_expert")]}


@pytest.mark.parametrize("command", ["collect", "run"])
def test_a_run_whose_file_another_catch_up_indexed_first_adds_no_label_twice(tmp_path, monkeypatch, command):
    """Round 1: another collect's catch-up can index and label a run's sealed file before the run itself does. The
    run then labelled it again: every label twice. It now adds only what is missing."""
    p = Platform.ephemeral(tmp_path / "home")
    real = L.index_session

    caught: list[list[str]] = []

    def other_catch_up_first(platform, path):
        if caught:  # the catch-up's own indexing, and the run's: the real one (no recursion)
            return real(platform, path)
        caught.append([])
        caught[0] = index_pending(platform, [])  # another run's catch-up got there first, once
        return real(platform, path)

    monkeypatch.setattr(L, "index_session", other_catch_up_first)
    if command == "collect":
        out = collect(p, episode_s=3.0, seed=3)
    else:
        out = run_sim_session(
            p,
            SimWiring(control_hz=30.0),
            episodes=1,
            workspace_id=WS,
            policy_name="scripted",
            episode_s=3.0,
            sim_time=True,
            threaded=False,
            allow_fakes=True,
        )
    monkeypatch.undo()
    assert caught == [[out.session_id]], caught  # the other catch-up indexed (and labelled) the run's file first
    (ep,) = Index(p.home / "index").episodes(out.session_id)
    rows = label_rows(p, ep.id)
    assert rows and len(rows) == len(set(rows)), rows
    assert [k for k, _ in rows].count("outcome") <= 1, rows


# ---------------------------------------------------------------- round 2: catch-up label identity, run outcomes


def test_catch_up_never_labels_a_session_from_another_file_at_its_name(tmp_path, monkeypatch):
    """Round 2 (Codex replaced.py): catch-up read whatever file was at an indexed session's name, so another
    session's file there gave it that session's ``teleop:`` label and dropped its own outcome. The file's sha256 is
    checked against the index first: on a mismatch nothing is read and the report names it."""
    import shutil

    from rplat.station import collect as C

    p = Platform.ephemeral(tmp_path / "home")

    def cut(*a, **kw):
        raise KeyboardInterrupt("probe: cut before the labels")

    monkeypatch.setattr(C, "_label_and_map", cut)
    first = interrupted_collect(p, seed=3)
    monkeypatch.undo()
    path = Path(first.path)
    path.rename(path.with_suffix(".hidden"))
    reset_stations()
    second = collect(p, teleop="sim_leader")
    shutil.copyfile(second.path, path)  # another session's file at the first one's name
    report: list[str] = []
    index_pending(p, report)
    (ep,) = Index(p.home / "index").episodes(first.session_id)
    assert label_rows(p, ep.id) == [], label_rows(p, ep.id)
    assert len(report) == 1 and path.name in report[0] and "nothing was read" in report[0], report


def test_a_run_cut_after_indexing_gets_its_outcomes_back_from_catch_up(tmp_path, monkeypatch):
    """Round 2 (Codex run_missing.py): ``rplat run`` recorded no ``outcome_evidence``, so a run cut between its
    indexing and its outcomes lost them for good, though round 1 said the next catch-up restores them. The run's
    outcome is now recorded at the episode's end, and the catch-up restores it."""
    p = Platform.ephemeral(tmp_path / "home")
    real = L.index_session

    def index_then_cut(*a, **kw):
        real(*a, **kw)
        raise KeyboardInterrupt("probe: cut after the index, before the outcomes")

    monkeypatch.setattr(L, "index_session", index_then_cut)
    with pytest.raises(SessionInterrupted) as got:
        run_sim_session(
            p,
            SimWiring(control_hz=30.0),
            episodes=1,
            workspace_id=WS,
            policy_name="scripted",
            episode_s=0.4,
            sim_time=True,
            threaded=False,
            allow_fakes=True,
        )
    monkeypatch.undo()
    out = got.value.result
    (res,) = out.episodes
    assert res.outcome in ("success", "failure")
    ends = [e["data"] for e in SessionReader(out.path).events() if e["type"] == "episode_end"]
    assert ends[0]["outcome_evidence"]["outcome"] == res.outcome
    report: list[str] = []
    index_pending(p, report)
    assert Index(p.home / "index").episode(res.episode_id).outcome == res.outcome and report == [], report


def test_catch_up_never_labels_from_bytes_swapped_in_only_while_it_reads(tmp_path, monkeypatch):
    """Round 3 (aba.py): ``restore_labels`` hashed the path, parsed it through another open, then hashed again, so
    another session's bytes swapped in only while it parsed (the session's own before and after) gave the session
    that session's ``teleop:`` label with no report line. It now parses only a copy of the bytes it hashed."""
    import shutil

    from rplat.data import session as S
    from rplat.station import collect as C

    p = Platform.ephemeral(tmp_path / "home")

    def cut(*a, **kw):
        raise KeyboardInterrupt("probe: cut before the labels")

    monkeypatch.setattr(C, "_label_and_map", cut)
    first = interrupted_collect(p, seed=3)
    monkeypatch.undo()
    a = Path(first.path)
    own = tmp_path / "a.bytes"
    shutil.copyfile(a, own)
    a.rename(a.with_suffix(".hidden"))
    reset_stations()
    second = collect(p, teleop="sim_leader")
    os.replace(a.with_suffix(".hidden"), a)

    def put(src):
        shutil.copyfile(src, str(a) + ".t")
        os.replace(str(a) + ".t", a)

    real = S.SessionReader
    armed = [True]

    class Swapping(real):
        def __init__(self, path, *args, **kw):
            self._swap = armed[0] and Path(path) == a
            if self._swap:
                armed[0] = False
                put(second.path)  # the other session's bytes, only while it is read
            super().__init__(path, *args, **kw)

        def events(self, *args, **kw):
            try:
                return super().events(*args, **kw)
            finally:
                if self._swap:
                    put(own)

    monkeypatch.setattr(S, "SessionReader", Swapping)
    report: list[str] = []
    index_pending(p, report)
    monkeypatch.undo()
    (ep,) = Index(p.home / "index").episodes(first.session_id)
    rows = label_rows(p, ep.id)
    assert ("label", "teleop:sim_leader") not in rows, (rows, report)
    assert ("label", "teleop:scripted_expert") in rows and report == [], (rows, report)


def test_a_run_whose_robot_cannot_tell_success_records_unknown_and_no_evidence(tmp_path, monkeypatch):
    """Round 3: ``run_judge`` recorded ``task_success()`` returning None (cannot know) as a failure. It is unknown,
    with no ``outcome_evidence``."""
    from rplat.adapters.robot.sim6 import Sim6Arm

    monkeypatch.setattr(Sim6Arm, "task_success", lambda self: None)
    out = run_sim_session(
        Platform.ephemeral(tmp_path / "home"),
        SimWiring(control_hz=30.0),
        episodes=1,
        workspace_id=WS,
        policy_name="scripted",
        episode_s=0.4,
        sim_time=True,
        threaded=False,
        allow_fakes=True,
    )
    (res,) = out.episodes
    ends = [e["data"] for e in SessionReader(out.path).events() if e["type"] == "episode_end"]
    assert res.outcome == "unknown" and "outcome_evidence" not in ends[0], (res.outcome, ends)


# ---------------------------------------------------------------- CHI-992: a failed setup reports every cleanup failure


def test_a_failed_setup_reports_a_failed_sim_close_and_leaves_nothing_open(tmp_path, monkeypatch):
    """Grok: when the simulator's close raised during ``abandon_setup``, the caller saw only the setup error, the
    arm stayed connected (the cameras' close raised first) and the loop's policy worker kept running. Now the setup
    error carries a note for the close failure, the arm is disconnected and the worker is stopped."""
    from rplat.adapters.sensors.sim import SimSensors
    from rplat.station import coverage

    p = Platform.ephemeral(tmp_path / "home")
    collect(p)  # enrolled, so the run's own simulator is the last one opened
    opened = []
    real_open = SimStation.open

    def open_(self):
        opened.append(self)
        return real_open(self)

    failing = []
    real_close = SimSensors.close

    def next_placements(self, n):
        failing.append(1)  # from here on (the run's own simulator) the cameras' close fails
        raise RuntimeError("probe: setup failed after the loop was built")

    def close(self):
        if failing:
            raise RuntimeError("probe: the cameras did not close")
        return real_close(self)

    monkeypatch.setattr(SimStation, "open", open_)
    monkeypatch.setattr(coverage.Coverage, "next_placements", next_placements)
    monkeypatch.setattr(SimSensors, "close", close)
    before = {t.ident for t in threading.enumerate()}
    with pytest.raises(RuntimeError, match="setup failed after the loop was built") as got:
        collect(p, placement="spread", threaded=True)
    notes = getattr(got.value, "__notes__", [])
    assert any("closing the simulator failed: RuntimeError: probe: the cameras did not close" in n for n in notes), (
        notes
    )
    assert opened and opened[-1].robot.connected is False
    workers = [t for t in threading.enumerate() if t.ident not in before and t.name == "policy-calls"]
    assert not any(t.is_alive() for t in workers)
    assert len(files(p)) == 1  # the first collect's: the failed setup's file is removed


def test_a_sim_station_whose_connect_fails_part_way_is_left_disconnected(monkeypatch):
    """Grok self-check: a connect that marked the arm connected and then failed (Ctrl-C) left it connected."""
    from rplat.adapters.robot.sim6 import Sim6Arm as Sim6

    real = Sim6.connect

    def connect(self):
        real(self)
        raise KeyboardInterrupt("probe: Ctrl-C after the arm connected")

    monkeypatch.setattr(Sim6, "connect", connect)
    st = SimStation(SimWiring(control_hz=30.0), allow_fakes=True)
    with pytest.raises(KeyboardInterrupt):
        st.open()
    assert st.robot.connected is False


def test_a_sim_station_close_that_fails_twice_raises_the_first_and_names_the_second(monkeypatch):
    """Grok self-check: the arm's disconnect failing replaced the cameras' close failure; the setup error then named
    only one. The first is raised, the second is a note on it, and a failed setup's note carries both."""
    from rplat.adapters.robot.sim6 import Sim6Arm as Sim6
    from rplat.adapters.sensors.sim import SimSensors

    st = SimStation(SimWiring(control_hz=30.0), allow_fakes=True).open()

    def close(self):
        raise RuntimeError("probe: the cameras did not close")

    def disconnect(self):
        raise RuntimeError("probe: arm bus stuck")

    monkeypatch.setattr(SimSensors, "close", close)
    monkeypatch.setattr(Sim6, "disconnect", disconnect)
    with pytest.raises(RuntimeError, match="cameras did not close") as got:
        st.close()
    assert any("disconnecting the arm failed too: RuntimeError: probe: arm bus stuck" in n for n in got.value.__notes__)
    caught: list[BaseException] = []
    problems: list[str] = []
    L._steps([("closing the simulator failed", st.close)], problems, caught)
    assert problems == [
        "closing the simulator failed: RuntimeError: probe: the cameras did not close; "
        "disconnecting the arm failed too: RuntimeError: probe: arm bus stuck"
    ], problems


# ---------------------------------------------------------------- CHI-1002: enrolment under the index lock


def test_two_first_collects_at_once_enrol_once_and_share_one_snapshot(tmp_path, monkeypatch):
    """Live lane: two first collects on one home both enrolled ('enrolled' twice, two version-1 snapshots at
    times). Enrolment now runs under the index lock: the first run enrols while the second waits, then finds the
    snapshot. The first enrolment waits up to 1 s for a second to come in, which on main it always did."""
    p = Platform.ephemeral(tmp_path / "home")
    real = snap.enroll
    inside: list[int] = []
    came = threading.Event()

    def enroll(*a, **kw):
        inside.append(threading.get_ident())
        if len(inside) == 1:
            came.wait(1.0)  # a second enrolment, if anything lets it in
        else:
            came.set()
        return real(*a, **kw)

    monkeypatch.setattr(snap, "enroll", enroll)

    class Checked(Exception):
        pass

    def run_check(**kw):
        raise Checked("stop here: the station check comes after enrolment")

    from rplat.station import health

    monkeypatch.setattr(health, "run_check", run_check)
    errors = []

    def one():
        try:
            collect(p)
        except Checked:
            pass
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=one) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not errors, errors
    assert len(inside) == 1, f"enrolled {len(inside)} times"
    (station,) = [s for s in p.meta.find(snap.Station, name="sim6")]
    assert [s.version for s in p.meta.find(StationSnapshot, station_id=station.id)] == [1]


def test_rplat_station_enroll_and_a_first_collect_never_enrol_at_once(tmp_path, monkeypatch):
    """Round 1 (Codex): ``rplat station enroll`` enrolled outside the index lock, so it could run alongside a first
    collect's enrolment and make a second version-1 snapshot. It now takes the same lock: never two at once."""
    from typer.testing import CliRunner

    from rplat.cli import build_app
    from rplat.station import health

    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    p = Platform.ephemeral(home)
    real = snap.enroll
    active, most = [0], [0]
    entered = threading.Event()

    def enroll(*a, **kw):
        active[0] += 1
        most[0] = max(most[0], active[0])
        entered.set()
        time.sleep(0.5)  # a second enrolment comes in here, if anything lets it
        try:
            return real(*a, **kw)
        finally:
            active[0] -= 1

    monkeypatch.setattr(snap, "enroll", enroll)

    class Checked(Exception):
        pass

    def run_check(**kw):
        raise Checked("stop after enrolment")

    monkeypatch.setattr(health, "run_check", run_check)
    results = []

    def cli_enroll():
        results.append(CliRunner().invoke(build_app(), ["station", "enroll", "sim6"]))

    def first_collect():
        entered.wait(10)
        try:
            collect(p)
        except Checked:
            pass

    ts = [threading.Thread(target=cli_enroll), threading.Thread(target=first_collect)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    assert results and results[0].exit_code == 0, results[0].output if results else None
    assert most[0] == 1, f"{most[0]} enrolments at once"
    (station,) = p.meta.find(snap.Station, name="sim6")
    assert [s.version for s in p.meta.find(StationSnapshot, station_id=station.id)] == [1]


def test_every_first_use_enrolment_goes_through_the_locked_helper():
    """Collect, run, and both rescue runs call ``enroll_on_first_use``, never ``enroll`` unlocked."""
    import inspect

    from rplat.rescue import escalation, takeover
    from rplat.station import collect as C

    for fn in (C.collect_sim_session, L.run_sim_session, takeover.run_takeover_session, escalation.run_rescue_session):
        src = inspect.getsource(fn)
        assert "snap.enroll(" not in src and "snap.enroll_on_first_use(" in src, fn.__name__


def test_catch_up_names_index_rebuild_for_a_sealed_file_with_no_marker(tmp_path):
    """A sealed file from before the ``recording_complete`` marker is skipped by catch-up with a line that names
    ``rplat index rebuild``, which reads it."""
    p = Platform.ephemeral(tmp_path / "home")
    (p.home / "sessions").mkdir(parents=True)
    sid = new_id("ses")
    meta = SessionMeta(
        session_id=sid,
        workspace_id=WS,
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="teleop",
        planner_adapter="none",
        started_at_ns=1,
    )
    w = SessionWriter(p.home / "sessions" / f"{sid}.mcap", meta, clock_ns=lambda: 2)
    w.close()
    report: list[str] = []
    assert index_pending(p, report) == []
    assert len(report) == 1 and "rplat index rebuild" in report[0] and sid in report[0], report


# ---------------------------------------------------------------- CHI-980: sessions reach the blob store


def test_a_collect_puts_its_sealed_session_in_the_blob_store_under_its_index_key(tmp_path):
    """A06 round 3: the station loop indexed the session but never stored it, so retention reported
    ``not_in_blob_store`` for every station session. The bytes stored are the bytes indexed."""
    p = Platform.ephemeral(tmp_path / "home")
    out = collect(p)
    key = f"sessions/{os.path.basename(out.path)}"
    ses = Index(p.home / "index").session(out.session_id)
    assert ses.raw_log_key == key and out.blob_key == key and out.blob_problem is None
    assert hashlib.sha256(p.blob.get(key)).hexdigest() == ses.raw_sha256


def test_rplat_run_puts_its_session_in_the_blob_store_too(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    out = run_sim_session(
        p,
        SimWiring(control_hz=30.0),
        episodes=1,
        workspace_id=WS,
        policy_name="scripted",
        episode_s=0.3,
        sim_time=True,
        threaded=False,
        allow_fakes=True,
    )
    key = f"sessions/{os.path.basename(out.path)}"
    assert out.blob_key == key and p.blob.exists(key)


def test_a_blob_store_that_fails_never_stops_the_run_and_is_named(tmp_path, monkeypatch):
    """Fail honestly: a put that fails leaves the session sealed and indexed locally, named in ``blob_problem``."""
    p = Platform.ephemeral(tmp_path / "home")

    real = p.blob.put

    def put(key, data):
        if key.startswith("sessions/"):
            raise OSError("probe: disk full")
        return real(key, data)

    monkeypatch.setattr(p.blob, "put", put)
    out = collect(p)
    assert out.file_state == FILE_INDEXED and out.blob_key is None
    assert "disk full" in out.blob_problem and not p.blob.exists(f"sessions/{os.path.basename(out.path)}")


def test_retention_frees_a_station_session_and_its_working_copy(tmp_path):
    """The ticket's check: collect a sim6 session, run retention with a short rule, and the blob and the working
    copy in home/sessions are both gone."""
    from rplat.data import retention
    from rplat.data.revision import Datasets

    p = Platform.ephemeral(tmp_path / "home")
    out = collect(p)
    ds = Datasets.from_platform(p, index=Index(p.home / "index"))
    later = time.time_ns() + 2 * 86400 * 10**9  # sim time runs ahead of the wall clock: two days on is past its end
    plan = retention.plan(ds, retention.Rule(older_than_days=1), now_ns=later)
    (v,) = [v for v in plan.verdicts if v.session_id == out.session_id]
    assert v.reason == "deletable", v
    done = retention.apply(ds, retention.Rule(older_than_days=1), now_ns=later)
    (v,) = [v for v in done.verdicts if v.session_id == out.session_id]
    assert v.reason == "deleted", v
    assert not p.blob.exists(f"sessions/{os.path.basename(out.path)}") and not os.path.exists(out.path)


# ---------------------------------------------------------------- the CLI says it (follow-ups once K2 merged)


@pytest.fixture
def cli_home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    return tmp_path / "home"


def cli(*args):
    from typer.testing import CliRunner

    from rplat.cli import build_app

    return CliRunner().invoke(build_app(), list(args))


@pytest.mark.parametrize("command", ["collect", "run"])
def test_the_cli_names_a_session_not_in_the_blob_store(cli_home, monkeypatch, command):
    """``rplat collect`` and ``rplat run`` print why an indexed session is not in the blob store."""
    from rplat.adapters.blob.local import LocalBlobStore

    real = LocalBlobStore.put

    def put(self, key, data):
        if key.startswith("sessions/"):
            raise OSError("probe: disk full")
        return real(self, key, data)

    monkeypatch.setattr(LocalBlobStore, "put", put)
    args = (
        ["collect", "--station", "sim6", "--teleop", "scripted_expert"]
        if command == "collect"
        else ["run", "--station", "sim6", "--policy", "scripted"]
    )
    r = cli(*args, "-n", "1", "--episode-s", "0.4")
    assert "sealed and indexed" in r.output, r.output
    assert "not in the blob store: putting sessions/" in r.output and "disk full" in r.output, r.output


def test_the_cli_prints_every_cleanup_failure_of_a_failed_setup(cli_home, monkeypatch):
    """A setup that fails, then a simulator close that fails while abandoning it: the command prints both."""
    from rplat.adapters.sensors.sim import SimSensors
    from rplat.station import coverage

    assert (
        cli(
            "collect", "--station", "sim6", "--teleop", "scripted_expert", "-n", "1", "--episode-s", "0.4", "--sim-time"
        ).exit_code
        == 0
    )  # enrolled: the next run's simulator is its own
    failing = []
    real_close = SimSensors.close

    def next_placements(self, n):
        failing.append(1)
        raise ValueError("probe: no placement")

    def close(self):
        if failing:
            raise RuntimeError("probe: the cameras did not close")
        return real_close(self)

    monkeypatch.setattr(coverage.Coverage, "next_placements", next_placements)
    monkeypatch.setattr(SimSensors, "close", close)
    r = cli(
        "collect",
        "--station",
        "sim6",
        "--teleop",
        "scripted_expert",
        "-n",
        "1",
        "--episode-s",
        "0.4",
        "--sim-time",
        "--placement",
        "spread",
    )
    assert r.exit_code == 2, r.output
    assert "probe: no placement" in r.output
    assert "closing the simulator failed: RuntimeError: probe: the cameras did not close" in r.output, r.output
