"""Raw sessions: one immutable MCAP file per session (ADR 0007).

``SessionWriter`` writes the file: every stream with its own ``log_time``, a per-channel ``sequence``, a
``WriteTimes`` record closing every chunk, and an explicit ``episode_commit`` once an episode is whole. The writer
owns chunk boundaries, so a chunk that reaches the disk always carries the write time of every message in it.
``SessionReader`` reads a file back as dicts and schema records. ``recover_unsealed`` makes a sealed copy of a file a
crash left without a footer; the original is never touched.

The station drives the writer from several threads, so every call takes one lock. Each write call also holds a
stop signal (Ctrl-C, SIGTERM) until it is done (``rplat.stop_signals``): the stop latch is set at once, from the
handler, and only the interrupt waits, so it lands between writes, never inside one. A write that fails or is
interrupted anyway marks the recording's ``problem``; a recording with a problem is never marked whole
(``recording_complete``), and once it is marked whole the writer takes no more data.
"""
from __future__ import annotations

import bisect
import contextlib
import hashlib
import json
import os
import secrets
import stat
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import rplat
from rplat import stop_signals
from rplat.adapters.mcap_io import FileWriter, RawFile
from rplat.data import msgs
from rplat.schema import Derivation, Frame, derived_id

FORMAT_VERSION = "1"
COMMIT_WAIT_S = 0.5  # how long an ended episode waits for lagging sensor streams
CHUNK_BYTES = 1 << 20
CHUNK_SECONDS = 1.0

EVENTS = "/session/events"
COMMITS = "/session/commits"
WRITE_TIMES = "/session/write_times"
CHUNK = "/policy/chunk"
PREDICTED_STATES = "/policy/predicted_states"
SYSTEM_TOPICS = frozenset({EVENTS, COMMITS, WRITE_TIMES})
RESERVED_EVENTS = frozenset({"episode_commit", "late_sample_dropped"})  # written only by the writer
META = "rplat.session"
META_END = "rplat.session.end"
META_RECOVERY = "rplat.recovery"  # in a recovered file: which session and which original bytes it came from
#: in a recovered file that left messages out (no channel record): what was skipped and the log times it covered
META_GAPS = "rplat.recovery.gaps"
#: the file's own word that its recording is whole: written last, by ``SessionWriter.mark_whole`` only
WHOLE = "recording_complete"

KIND_SCHEMA = {
    "joint_states": msgs.JOINT_STATE, "action_commanded": msgs.JOINT_STATE, "action_applied": msgs.JOINT_STATE,
    "control_step": "rplat_msgs/msg/ControlStep", "camera": msgs.COMPRESSED_IMAGE,
    "chunk": "rplat_msgs/msg/ActionChunk", "predicted_states": "rplat_msgs/msg/PredictedStates",
    "predicted_image": "rplat_msgs/msg/PredictedFrame", "events": "rplat_msgs/msg/Event",
    "commits": "rplat_msgs/msg/Event", "write_times": "rplat_msgs/msg/WriteTimes",
}


def joint_topic(role: str) -> str:
    return f"/arm/{role}/joint_states"


def commanded_topic(role: str) -> str:
    return f"/arm/{role}/action/commanded"


def applied_topic(role: str) -> str:
    return f"/arm/{role}/action/applied"


def control_topic(role: str) -> str:
    return f"/arm/{role}/control_step"


def camera_topic(role: str) -> str:
    return f"/camera/{role}/image/compressed"


def predicted_image_topic(role: str) -> str:
    return f"/policy/predicted/{role}/image"


class SessionError(Exception):
    """A raw session file cannot be written or read as asked."""


class SealedError(SessionError):
    """The session file is sealed: it takes no more writes."""


class EpisodeError(SessionError):
    """An episode call out of order: the station starts the next episode only after the last one is committed."""


class MarkedWhole(SessionError):
    """The recording was marked whole (``recording_complete``): it takes no more data. The write is refused and
    listed in ``SessionWriter.refused``; the file stays whole."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


FileState = tuple[int, int, int, int, int]  # (device, inode, size, mtime ns, ctime ns) of the file at a path


def _state(st: os.stat_result) -> FileState:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def file_state(path: Path) -> FileState:
    """The state of the file at ``path`` now (``sha256_and_state``)."""
    return _state(os.stat(path))


def sha256_and_state(path: Path) -> tuple[str, FileState]:
    """The sha256 of the file at ``path`` and the state of the file it read, from one open handle (the state is read
    before the bytes). A parse of ``path`` after this parsed exactly these bytes when ``check_unchanged`` then finds
    the same state: a replace, a rename (back) or a write of the file all change its inode or its ctime."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        state = _state(os.fstat(f.fileno()))
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest(), state


def check_unchanged(path: Path, state: FileState) -> None:
    """Raise ``SessionError`` unless the file at ``path`` is still the one ``state`` was read from, unchanged."""
    try:
        now = file_state(path)
    except FileNotFoundError:
        now = None
    if now != state:
        raise SessionError(f"{Path(path).name} changed while it was read (another file took its name, or it was "
                           "written): what was hashed is not what was parsed, so it is not used")


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def station_clock() -> Callable[[], int]:
    """The station clock: a monotonic clock plus the epoch offset measured now (ADR 0007), in ns."""
    offset = time.time_ns() - time.monotonic_ns()
    return lambda: time.monotonic_ns() + offset


@dataclass
class SessionMeta:
    """The ``rplat.session`` metadata record: facts known at capture."""

    session_id: str
    workspace_id: str
    station_id: str
    snapshot_id: str
    snapshot_digest: str
    mode: str
    operator_id: str | None = None
    planner_adapter: str = ""
    planner_version: str = ""
    tool_server_version: str = ""
    started_at_ns: int = 0
    format_version: str = FORMAT_VERSION
    rplat_version: str = ""

    def to_record(self) -> dict[str, str]:
        d = {k: ("" if v is None else str(v)) for k, v in self.__dict__.items()}
        d["rplat_version"] = d["rplat_version"] or str(rplat.__version__)
        return d

    @classmethod
    def from_record(cls, d: Mapping[str, str]) -> "SessionMeta":
        kw = {k: d.get(k, "") for k in cls.__dataclass_fields__}
        kw["operator_id"] = kw["operator_id"] or None
        kw["started_at_ns"] = int(kw["started_at_ns"] or 0)
        return cls(**kw)


@dataclass
class _Stream:
    topic: str
    schema: msgs.Schema
    channel: int
    sensor: bool
    names: list[str] = field(default_factory=list)
    frame_id: str = ""
    seq: int = 0
    latest: int = 0  # newest capture time seen, for sensor streams


@dataclass
class _Pending:
    episode_id: str
    start: int
    end: int
    armed: int  # write clock time of the end call


class SessionWriter:
    """Writes one session file. Create it, register streams, write, then ``close()`` (or use ``with``)."""

    def __init__(self, path: str | Path, meta: SessionMeta, *, clock_ns: Callable[[], int] | None = None,
                 commit_wait_s: float = COMMIT_WAIT_S, chunk_bytes: int = CHUNK_BYTES,
                 chunk_seconds: float = CHUNK_SECONDS, markers: Mapping[str, Mapping[str, str]] | None = None):
        """``markers`` are extra metadata records the writer states about the file (a generator's run marker).
        They go right after ``rplat.session`` and may not reuse its name or the recovery record's."""
        self.path = Path(path)
        for name, rec in (markers or {}).items():
            if name in (META, META_END, META_RECOVERY, META_GAPS) or not isinstance(name, str) or not name.strip():
                raise SessionError(f"marker name {name!r} is reserved or blank")
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in dict(rec).items()):
                raise SessionError(f"marker {name} must map text to text")
        self._clock = clock_ns or station_clock()
        self._commit_wait = round(commit_wait_s * 1e9)
        self._chunk_limit = chunk_bytes
        self._chunk_ns = round(chunk_seconds * 1e9)
        self._lock = threading.RLock()
        self._streams: dict[str, _Stream] = {}
        self._chunk: list[tuple[str, int, int, int]] = []  # topic, log_time, sequence, write time
        self._chunk_size = 0
        self._chunk_opened = 0
        self._episode: tuple[str, int] | None = None  # open episode: id, start log_time
        self._pending: _Pending | None = None
        self._committed: list[tuple[int, int, str]] = []  # start, end, id of committed episodes, in order
        self._closed = False
        self._end_written = False  # the session end metadata is written once, even if close() runs twice
        #: the first write that failed or was interrupted (any exception, Ctrl-C included), or None. Set by the
        #: writer itself (and by ``mark_problem``): never only in an event that may not reach the file
        self.problem: str | None = None
        #: ``recording_complete`` is written: every write after it is refused (``MarkedWhole``)
        self.whole = False
        #: the writes refused because the recording was already marked whole, in order
        self.refused: list[str] = []
        self.read_only = False  # set by close(): the sealed file was made read-only
        #: a file step the library may have left half done (a chunk close, a sync, the footer) failed: nothing more
        #: goes through the library, so it can never write a chunk twice or a footer over a half one
        self._file_broken: str | None = None
        #: why ``close`` left the file unsealed (a recording with a problem is never sealed), or None
        self.left_unsealed: str | None = None
        self.meta = meta
        if not meta.started_at_ns:
            meta.started_at_ns = self._clock()
        if self.path.exists():
            raise SessionError(f"{self.path} exists: a session file is written once, recover or read it instead")
        self._fw = FileWriter(self.path, profile="rplat")
        try:  # a constructor that fails removes the file it created (Ctrl-C included): no session half made
            self._fw.metadata(META, meta.to_record())  # outside chunks, right after the header: survives any crash
            for name, rec in (markers or {}).items():
                self._fw.metadata(name, dict(rec))
            self._fw.sync()
            for kind, topic in (("events", EVENTS), ("commits", COMMITS), ("write_times", WRITE_TIMES)):
                self.add_stream(topic, kind=kind)
        except BaseException:
            try:
                self._fw.abandon()
            finally:
                self.path.unlink(missing_ok=True)
            raise

    # ---------------------------------------------------------------- streams

    def add_stream(self, topic: str, *, kind: str, role: str | None = None, names: Sequence[str] = (),
                   nominal_hz: float | None = None, sensor: bool = False, frame_id: str = "") -> None:
        """Register a topic. ``sensor`` streams (joint states, cameras) gate episode commits."""
        with self._writing(f"add_stream {topic}"):
            if topic in self._streams:
                raise SessionError(f"topic {topic} is already registered")
            schema = msgs.schema(KIND_SCHEMA[kind])
            meta = {"kind": kind, "role": role or "", "names": json.dumps(list(names)), "sensor": "1" if sensor else "0",
                    "nominal_hz": "" if nominal_hz is None else repr(float(nominal_hz)), "frame_id": frame_id}
            ch = self._fw.channel(topic, schema.name, schema.schema_encoding, schema.data, schema.message_encoding,
                                  meta)
            self._streams[topic] = _Stream(topic, schema, ch, sensor, list(names), frame_id)

    def add_arm(self, role: str, joints: Sequence[str], nominal_hz: float) -> None:
        """The four topics of one arm: measured joints, commanded and applied action, control step."""
        self.add_stream(joint_topic(role), kind="joint_states", role=role, names=joints, nominal_hz=nominal_hz,
                        sensor=True)
        self.add_stream(commanded_topic(role), kind="action_commanded", role=role, names=joints, nominal_hz=nominal_hz)
        self.add_stream(applied_topic(role), kind="action_applied", role=role, names=joints, nominal_hz=nominal_hz)
        self.add_stream(control_topic(role), kind="control_step", role=role, names=joints, nominal_hz=nominal_hz)

    def add_camera(self, role: str, nominal_hz: float | None = None, frame_id: str | None = None) -> None:
        self.add_stream(camera_topic(role), kind="camera", role=role, nominal_hz=nominal_hz, sensor=True,
                        frame_id=frame_id or f"{role}_optical_frame")

    def add_policy(self, *, predicted_states: bool = False, predicted_cameras: Iterable[str] = ()) -> None:
        self.add_stream(CHUNK, kind="chunk")
        if predicted_states:
            self.add_stream(PREDICTED_STATES, kind="predicted_states")
        for role in predicted_cameras:
            self.add_stream(predicted_image_topic(role), kind="predicted_image", role=role)

    # ---------------------------------------------------------------- core write

    def _check_open(self) -> None:
        if self._closed:
            raise SealedError(f"{self.path} is sealed: a session file takes no more writes")
        if self._file_broken is not None:  # the library may have half a chunk out: it is never asked again
            raise SessionError(f"{self.path}: a file step failed ({self._file_broken}); no more writes")

    @contextlib.contextmanager
    def _writing(self, what: str) -> Iterator[None]:
        """One write call: under the lock, with a Ctrl-C held until it is done (so it lands between writes, never
        inside one), on an open file that is not yet marked whole. A write after the marker is refused and listed."""
        with self._lock, stop_signals.held():
            self._check_open()
            if self.whole:
                self.refuse(what)
                raise MarkedWhole(f"{self.path}: the recording is marked whole, {what} is refused")
            yield

    def refuse(self, what: str) -> None:
        """List a write refused because the recording is already marked whole (the run reports the list)."""
        with self._lock:
            self.refused.append(what)

    @contextlib.contextmanager
    def _io(self, what: str) -> Iterator[None]:
        """A step that touches the file: whatever it raises (any exception, Ctrl-C included) marks the problem."""
        try:
            yield
        except BaseException as e:
            self.mark_problem(f"{what}: {type(e).__name__}: {e}")
            raise

    def mark_problem(self, why: str) -> None:
        """Mark the recording as having a problem (the first one is kept): it is never marked whole, and ``close``
        adds no more data to it. The loop's guard calls it for a write that failed outside the writer."""
        with self._lock:
            if self.problem is None:
                self.problem = why

    def _file_step(self, what: str, fn: Callable[[], None]) -> None:
        """A library step that writes to the file (a chunk close, a sync). One that fails may have left part of
        its bytes behind, so the library is never asked to write again (``close`` leaves the file unsealed)."""
        try:
            fn()
        except BaseException as e:
            self._file_broken = self._file_broken or f"{what}: {type(e).__name__}: {e}"
            raise

    def _put(self, topic: str, log_time: int, msg: dict, publish: int | None = None) -> int:
        st = self._streams.get(topic)
        if st is None:
            raise SessionError(f"topic {topic} is not registered")
        data = st.schema.encode(msg)
        with self._io(f"writing {topic}"):
            seq = st.seq
            st.seq += 1
            now = self._clock()
            self._fw.add(st.channel, log_time, log_time if publish is None else publish, seq, data)
            if topic != WRITE_TIMES:
                if not self._chunk:
                    self._chunk_opened = now
                self._chunk.append((topic, log_time, seq, now))
                self._chunk_size += len(data) + 32
        return seq

    def _flush_chunk(self) -> None:
        """Close the chunk: its ``WriteTimes`` record goes in first, so the chunk holds its own write times."""
        if not self._chunk:
            return
        with self._io("closing a chunk"):
            now = self._clock()
            topics = sorted({t for t, *_ in self._chunk})
            index = {t: i for i, t in enumerate(topics)}
            rec = {"header": msgs.header(now), "topics": topics, "topic_index": [index[t] for t, *_ in self._chunk],
                   "log_time": [m[1] for m in self._chunk], "sequence": [m[2] for m in self._chunk],
                   "write_time": [m[3] for m in self._chunk]}
            self._put(WRITE_TIMES, now, rec)
            self._file_step("closing a chunk", self._fw.close_chunk)
            self._chunk, self._chunk_size = [], 0  # only once the chunk is in the file

    def _after_write(self) -> None:
        self._poll()
        if self._chunk and (self._chunk_size >= self._chunk_limit
                            or self._clock() - self._chunk_opened >= self._chunk_ns):
            self._flush_chunk()

    def poll(self) -> None:
        """Let time pass: close an old chunk and commit an episode that waited long enough."""
        with self._lock, stop_signals.held():
            # once marked whole nothing is pending and no chunk is open; once a file step failed nothing is written
            if not self._closed and not self.whole and self._file_broken is None:
                self._after_write()

    # ---------------------------------------------------------------- sensor streams

    def _sensor(self, topic: str, t_ns: int, msg: dict, receive_ns: int | None) -> int:
        with self._writing(topic):
            seq = self._put(topic, t_ns, msg, max(t_ns, self._clock() if receive_ns is None else receive_ns))
            st = self._streams[topic]
            st.latest = max(st.latest, t_ns)
            late = self._late_episode(t_ns)
            if late is not None:
                self._write_commit_record("late_sample_dropped", late,
                                          {"episode_id": late, "topic": topic, "sequence": seq})
            self._after_write()
            return seq

    def _late_episode(self, t_ns: int) -> str | None:
        """The committed episode whose time range holds ``t_ns``: a sample from inside it that came too late."""
        i = bisect.bisect_right(self._committed, (t_ns, float("inf"), "")) - 1
        if i >= 0 and self._committed[i][0] <= t_ns <= self._committed[i][1]:
            return self._committed[i][2]
        return None

    def joint_states(self, role: str, t_ns: int, position: Sequence[float], velocity: Sequence[float] = (),
                     effort: Sequence[float] = (), *, receive_ns: int | None = None) -> int:
        topic = joint_topic(role)
        return self._sensor(topic, t_ns, self._joint_msg(topic, t_ns, role, position, velocity, effort), receive_ns)

    def _joint_msg(self, topic: str, t_ns: int, role: str, position, velocity=(), effort=()) -> dict:
        if topic not in self._streams:
            raise SessionError(f"topic {topic} is not registered: add_arm or add_camera first")
        names = self._streams[topic].names
        for what, v in (("position", position), ("velocity", velocity), ("effort", effort)):
            if len(v) not in (0, len(names)):
                raise SessionError(f"{topic} {what}: {len(v)} values for {len(names)} joints")
        return {"header": msgs.header(t_ns, role), "name": names, "position": [float(x) for x in position],
                "velocity": [float(x) for x in velocity], "effort": [float(x) for x in effort]}

    def image(self, role: str, t_ns: int, jpeg: bytes, *, receive_ns: int | None = None) -> int:
        topic = camera_topic(role)
        return self._sensor(topic, t_ns, {"timestamp": t_ns, "frame_id": self._streams[topic].frame_id, "data": jpeg, "format": "jpeg"},
                            receive_ns)

    # ---------------------------------------------------------------- station-made streams

    def action_commanded(self, role: str, t_ns: int, values: Sequence[float], *, space: str = "joint_position") -> int:
        return self._action(commanded_topic(role), role, t_ns, values, space)

    def action_applied(self, role: str, t_ns: int, values: Sequence[float], *, space: str = "joint_position") -> int:
        return self._action(applied_topic(role), role, t_ns, values, space)

    def _action(self, topic: str, role: str, t_ns: int, values, space: str) -> int:
        if space not in ("joint_position", "joint_velocity"):
            raise SessionError("action topics take a joint_position or joint_velocity command")
        with self._writing(topic):
            pos, vel = (values, ()) if space == "joint_position" else ((), values)
            seq = self._put(topic, t_ns, self._joint_msg(topic, t_ns, role, pos, vel))
            self._after_write()
            return seq

    def control_step(self, role: str, t_ns: int, step: int, *, control_source: str, takeover_phase: str,
                     policy_call_id: str = "", chunk_offset: int | None = None, flags: Sequence[str] = (),
                     applied_time_ns: int | None = None) -> int:
        msg = {"header": msgs.header(t_ns, role), "step": step, "control_source": control_source,
               "takeover_phase": takeover_phase, "policy_call_id": policy_call_id,
               "chunk_offset": -1 if chunk_offset is None else chunk_offset, "flags": list(flags),
               "applied_time": msgs.stamp(applied_time_ns or 0)}
        with self._writing(control_topic(role)):
            seq = self._put(control_topic(role), t_ns, msg)
            self._after_write()
            return seq

    def chunk(self, response_ns: int, *, policy_call_id: str, checkpoint_id: str, names: Sequence[str],
              horizon: int, dt: float, data: Sequence[float], request_ns: int, obs_capture_ns: int,
              observations: Sequence[tuple[str, int, int]] = ()) -> int:
        """One action chunk as the policy returned it (``log_time`` is the response time), with the observation
        messages it consumed as (topic, log_time, sequence)."""
        msg = {"header": msgs.header(obs_capture_ns), "policy_call_id": policy_call_id, "checkpoint_id": checkpoint_id,
               "names": list(names), "horizon": horizon, "dt": dt, "data": [float(x) for x in data],
               "request_time": msgs.stamp(request_ns), "response_time": msgs.stamp(response_ns),
               "obs_topics": [o[0] for o in observations], "obs_log_time": [o[1] for o in observations],
               "obs_sequence": [o[2] for o in observations]}
        with self._writing(CHUNK):
            seq = self._put(CHUNK, response_ns, msg)
            self._after_write()
            return seq

    def predicted_states(self, response_ns: int, *, policy_call_id: str, names: Sequence[str], horizon: int,
                         dt: float, data: Sequence[float], obs_capture_ns: int) -> int:
        msg = {"header": msgs.header(obs_capture_ns), "policy_call_id": policy_call_id, "names": list(names),
               "horizon": horizon, "dt": dt, "data": [float(x) for x in data]}
        with self._writing(PREDICTED_STATES):
            seq = self._put(PREDICTED_STATES, response_ns, msg)
            self._after_write()
            return seq

    def predicted_frame(self, role: str, response_ns: int, *, policy_call_id: str, offset: int, dt: float,
                        image: bytes, obs_capture_ns: int, format: str = "jpeg") -> int:
        msg = {"header": msgs.header(obs_capture_ns, role), "policy_call_id": policy_call_id, "offset": offset,
               "dt": dt, "format": format, "data": image}
        with self._writing(predicted_image_topic(role)):
            seq = self._put(predicted_image_topic(role), response_ns, msg)
            self._after_write()
            return seq

    # ---------------------------------------------------------------- events and episodes

    def _event(self, topic: str, type_: str, data: Mapping[str, Any], episode_id: str | None, t_ns: int) -> int:
        msg = {"header": msgs.header(t_ns), "type": type_, "episode_id": episode_id or "",
               "data_json": canonical_json(dict(data))}
        return self._put(topic, t_ns, msg)

    def event(self, type_: str, data: Mapping[str, Any] | None = None, *, episode_id: str | None = None,
              t_ns: int | None = None) -> int:
        """A station event on ``/session/events`` (clock_sync, policy_load, takeover_start, stop_latch, ...).
        ``recording_complete`` (``WHOLE``) is written the one way it may be: ``mark_whole``."""
        if type_ in RESERVED_EVENTS or type_ in ("episode_start", "episode_end"):
            raise SessionError(f"{type_} is written by its own method, never as a plain event")
        if type_ == WHOLE:
            return self.mark_whole(data, t_ns=t_ns)
        with self._writing(f"event {type_}"):
            seq = self._event(EVENTS, type_, data or {}, episode_id, self._clock() if t_ns is None else t_ns)
            self._after_write()
            return seq

    def begin_episode(self, episode_id: str, *, source: str, t_ns: int | None = None, task_id: str | None = None,
                      task_version: int | None = None, trial_plan_id: str | None = None,
                      trial_index: int | None = None, checkpoint_id: str | None = None,
                      planner_config_id: str | None = None, initial_condition: Mapping[str, Any] | None = None,
                      provenance: str | None = None, license: str | None = None, owner: str | None = None,
                      consent: str | None = None, restrictions: Sequence[str] | None = None) -> int:
        with self._writing("episode_start"):
            self._poll()
            if self._pending is not None:
                raise EpisodeError(f"episode {self._pending.episode_id} is not committed yet: wait for it (poll) "
                                   "before the next one starts")
            if self._episode is not None:
                raise EpisodeError(f"episode {self._episode[0]} is still open")
            t = self._clock() if t_ns is None else t_ns
            data = {"episode_id": episode_id, "task_id": task_id, "task_version": task_version,
                    "trial_plan_id": trial_plan_id, "trial_index": trial_index, "checkpoint_id": checkpoint_id,
                    "planner_config_id": planner_config_id, "source": source,
                    "initial_condition": dict(initial_condition or {})}
            # rights live in the raw file when the writer states them, so a rebuild keeps them (generated data)
            for key, val in (("provenance", provenance), ("license", license), ("owner", owner), ("consent", consent)):
                if val is not None:
                    data[key] = val
            if restrictions is not None:  # in the form rplat writes them (CHI-1030); anything odd left for the index
                from rplat.data.rights import normal_restriction

                data["restrictions"] = [(normal_restriction(x) or x) if isinstance(x, str) else x for x in restrictions]
            seq = self._event(EVENTS, "episode_start", data, episode_id, t)
            self._episode = (episode_id, t)
            self._after_write()
            return seq

    def end_episode(self, reason: str = "finished", *, t_ns: int | None = None,
                    extra: Mapping[str, Any] | None = None) -> int:
        """Write ``episode_end``. The episode is not complete until its commit: that follows once every sensor
        stream delivers a sample captured after the end, or after ``commit_wait_s``. ``extra`` adds fields to the
        event's data (``outcome_evidence``), never replacing ``episode_id`` or ``reason``."""
        with self._writing("episode_end"):
            if self._episode is None:
                raise EpisodeError("no episode is open")
            ep, start = self._episode
            t = self._clock() if t_ns is None else t_ns
            if extra and {"episode_id", "reason"} & set(extra):
                raise ValueError("extra may not replace episode_id or reason")
            seq = self._event(EVENTS, "episode_end", {**(extra or {}), "episode_id": ep, "reason": reason}, ep, t)
            self._episode = None
            self._pending = _Pending(ep, start, t, self._clock())
            self._after_write()
            return seq

    @property
    def committed(self) -> bool:
        """True when no episode is open or waiting for its commit."""
        with self._lock:
            return self._episode is None and self._pending is None

    def _poll(self) -> None:
        p = self._pending
        if p is None:
            return
        behind = [t for t, st in self._streams.items() if st.sensor and st.latest <= p.end]
        if not behind or self._clock() - p.armed >= self._commit_wait:
            self._commit(p)

    def _commit(self, p: _Pending, *, session_end: bool = False) -> None:
        late = sorted(t for t, st in self._streams.items() if st.sensor and st.latest <= p.end)
        last = {t: st.seq - 1 for t, st in self._streams.items() if st.seq > 0 and t != WRITE_TIMES}
        data: dict[str, Any] = {"episode_id": p.episode_id, "start_log_time_ns": p.start, "end_log_time_ns": p.end,
                                "last_sequence": last, "late_streams": late}
        if session_end:
            data["session_end"] = True  # the session closed: streams that had not caught up is no fault
        with self._io(f"committing episode {p.episode_id}"):
            self._write_commit_record("episode_commit", p.episode_id, data)
            self._flush_chunk()  # the commit is the last message before WriteTimes
            self._file_step("syncing a commit", self._fw.sync)
            # done only once durable: the record written, its chunk closed and synced. A commit that fails at any
            # step stays pending (and the recording has a problem, so nothing commits it again)
            self._pending = None
            self._committed.append((p.start, p.end, p.episode_id))

    def _write_commit_record(self, type_: str, episode_id: str, data: Mapping[str, Any]) -> int:
        return self._event(COMMITS, type_, data, episode_id, self._clock())

    # ---------------------------------------------------------------- whole and seal

    def mark_whole(self, data: Mapping[str, Any] | None = None, *, t_ns: int | None = None) -> int:
        """Write ``recording_complete`` (``WHOLE``): the file's word that its recording is whole. Refused when any
        write failed or was interrupted (``problem``). An episode still open is ended (aborted) and every episode
        is committed first, then the writer closes to data, then the marker is written, its chunk closed and
        synced. From here every data write is refused (``MarkedWhole``) and listed in ``refused``. A failure while
        writing the marker is a problem too: such a file is never sealed (``close``)."""
        with self._lock, stop_signals.held():
            self._check_open()
            if self.whole:
                raise MarkedWhole(f"{self.path}: the recording is already marked whole")
            if self.problem is not None:
                raise SessionError(f"{self.path}: not marking the recording whole, a write failed: {self.problem}")
            if self._episode is not None:
                self.end_episode("aborted")
            if self._pending is not None:
                self._commit(self._pending, session_end=True)
            self.whole = True  # closed to data first, then the marker
            with self._io(f"writing {WHOLE}"):
                seq = self._event(EVENTS, WHOLE, dict(data or {}), None, self._clock() if t_ns is None else t_ns)
                self._flush_chunk()
                self._file_step("syncing the marker", self._fw.sync)
            return seq

    def close(self) -> None:
        """Commit what is pending, write the footer and fsync. The file is read-only from here on. Safe to call
        again after one that was interrupted: each step that finished is not done twice, and a stop signal that
        comes while it runs latches at once and is raised once it is done.

        A recording with a problem is never sealed: it gets no more data (no episode end, no commit), its chunk in
        progress is closed so every sample written so far reaches the disk (unless a file step failed, when the
        library is not asked again), and the file is closed with no footer, for ``recover_unsealed``.
        ``left_unsealed`` says why. One whose problem came while its marker was being written raises
        ``SessionError`` as well. A footer that fails part way is a problem too: the file is left unsealed the same
        way. A seal that failed before the footer was started, or in its sync, is safe to retry."""
        with self._lock, stop_signals.held():
            if self._closed:
                return
            if self.problem is None:
                try:
                    if self._episode is not None:
                        self.end_episode("aborted")
                    if self._pending is not None:
                        self._commit(self._pending, session_end=True)
                    self._flush_chunk()
                except BaseException:
                    self._leave_unsealed()  # the step that failed set the problem: no footer
                    raise
            if self.problem is None and self._file_broken is None:
                try:
                    # the seal (session end record, footer) is no recording write: the data is whole and synced
                    # before it. One that fails leaves the file unsealed and never indexed
                    if not self._end_written:
                        self._fw.metadata(META_END, {"ended_at_ns": str(self._clock())})
                        self._end_written = True
                    self._fw.finish()
                except BaseException as e:
                    if self._fw.footer_failed:  # half a footer may be in the file: never sealed, never retried
                        self._file_broken = f"sealing: {type(e).__name__}: {e}"
                        self.mark_problem(self._file_broken)
                        self._leave_unsealed()
                    raise  # otherwise nothing of the footer is written yet, or only its sync failed: a retry is safe
                self._closed = True
                try:
                    os.chmod(self.path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                except OSError as e:  # finish() sealed it: a file left writable is a warning, never a seal failure
                    self.read_only = False
                    warnings.warn(f"{self.path} is sealed but could not be made read-only: {type(e).__name__}: {e}",
                                  stacklevel=2)
                else:
                    self.read_only = True
                return
            self._leave_unsealed()
            if self.whole:
                raise SessionError(f"{self.path}: not sealing, writing the recording_complete marker failed: "
                                   f"{self.problem}")

    def _leave_unsealed(self) -> None:
        """Close the file with no footer, after its chunk in progress if the library can still write it."""
        try:
            if self._file_broken is None and self._chunk:
                with contextlib.suppress(Exception):  # it failed: the problem is set, what reached the disk stays
                    with self._io("closing the last chunk of an unsealed file"):
                        self._flush_chunk()
        finally:
            self._fw.leave_unsealed()
            self._closed = True
            self.left_unsealed = f"a write failed, left unsealed for recover_unsealed: {self.problem}"

    def abandon(self) -> None:
        """Drop the file handle without a footer, as a crash would. The file stays unsealed."""
        with self._lock:
            if not self._closed:
                self._fw.abandon()
                self._closed = True

    def __enter__(self) -> "SessionWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abandon()


# ---------------------------------------------------------------- read


@dataclass(frozen=True)
class Message:
    topic: str
    log_time_ns: int
    publish_time_ns: int
    sequence: int
    write_time_ns: int | None  # from the chunk's WriteTimes record
    data: Any  # a dict for the schemas in rplat.data.msgs, else bytes


@dataclass(frozen=True)
class StreamInfo:
    topic: str
    schema_name: str
    kind: str
    role: str | None
    names: tuple[str, ...]
    nominal_hz: float | None
    sensor: bool
    frame_id: str
    message_count: int
    first_log_time_ns: int | None
    last_log_time_ns: int | None


class SessionReader:
    """Reads a session file, sealed or not. An unsealed file is read as far as its whole chunks go (``torn``)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._raw = RawFile(self.path)
        meta = dict(self._raw.metadata).get(META)
        if meta is None:
            raise SessionError(f"{self.path} has no {META} record: not a raw session file")
        self.meta = SessionMeta.from_record(meta)
        end = dict(self._raw.metadata).get(META_END)
        self.ended_at_ns = int(end["ended_at_ns"]) if end else None
        self._streams: list[StreamInfo] | None = None
        self._write_times: dict[tuple[str, int], int] | None = None

    @property
    def sealed(self) -> bool:
        return self._raw.sealed

    def metadata_record(self, name: str) -> dict[str, str] | None:
        """One metadata record of the file (``rplat.recovery``, a writer's marker), None when the file has none."""
        rec = dict(self._raw.metadata).get(name)
        return dict(rec) if rec is not None else None

    @property
    def recovery_record(self) -> dict[str, str] | None:
        """What a recovered copy says about its original (session and source sha256); None for any other file."""
        return self.metadata_record(META_RECOVERY)

    @property
    def recovery_gaps(self) -> list[tuple[int, int]]:
        """The log time spans a recovery left messages out of (``META_GAPS``); empty when it left none out."""
        if self.recovery_record is None:
            return []
        rec = self.metadata_record(META_GAPS)
        return [(int(a), int(b)) for a, b in json.loads(rec["gaps"])] if rec is not None else []

    @property
    def torn(self) -> bool:
        """True when an unsealed file ended inside a chunk: the rest of that chunk is gone."""
        return self._raw.torn

    def _decode(self, m) -> Any:
        dec = msgs.decoder_for(m.channel.schema_name, m.channel.schema_encoding, m.channel.schema_data)
        return dec(m.data) if dec else m.data

    def streams(self) -> list[StreamInfo]:
        if self._streams is None:
            stats: dict[str, list[int]] = {}
            for m in self._raw.iter_messages():
                s = stats.setdefault(m.channel.topic, [0, m.log_time, m.log_time])
                s[0] += 1
                s[1], s[2] = min(s[1], m.log_time), max(s[2], m.log_time)
            out = []
            for ch in sorted(self._raw.channels.values(), key=lambda c: c.id):
                md = ch.metadata
                n, first, last = stats.get(ch.topic, (0, None, None))
                hz = md.get("nominal_hz")
                out.append(StreamInfo(ch.topic, ch.schema_name, md.get("kind", ""), md.get("role") or None,
                                      tuple(json.loads(md.get("names", "[]"))), float(hz) if hz else None,
                                      md.get("sensor") == "1", md.get("frame_id", ""), n, first, last))
            self._streams = out
        return self._streams

    def write_times(self) -> dict[tuple[str, int], int]:
        """(topic, sequence) -> write time, from every ``WriteTimes`` record."""
        if self._write_times is None:
            out = {}
            for m in self._raw.iter_messages([WRITE_TIMES]):
                d = self._decode(m)
                for i, lt, sq, wt in zip(d["topic_index"], d["log_time"], d["sequence"], d["write_time"]):
                    out[(d["topics"][i], sq)] = wt
            self._write_times = out
        return self._write_times

    def messages(self, topics: Iterable[str] | None = None, *, decode: bool = True) -> Iterator[Message]:
        """Messages in ``log_time`` order (file order for an unsealed file), with their write times."""
        wt = self.write_times()
        want = list(topics) if topics is not None else None
        for m in self._raw.iter_messages(want):
            yield Message(m.channel.topic, m.log_time, m.publish_time, m.sequence,
                          wt.get((m.channel.topic, m.sequence)), self._decode(m) if decode else m.data)

    def events(self) -> list[dict[str, Any]]:
        """Every record on ``/session/events`` and ``/session/commits``, as dicts, in file topic and sequence order."""
        out = []
        for m in self._raw.iter_messages([EVENTS, COMMITS]):
            d = self._decode(m)
            out.append({"topic": m.channel.topic, "sequence": m.sequence, "log_time_ns": m.log_time,
                        "type": d["type"], "episode_id": d["episode_id"] or None, "data": json.loads(d["data_json"])})
        out.sort(key=lambda e: (e["log_time_ns"], e["topic"] == COMMITS, e["sequence"]))  # a commit follows its end
        return out

    def frames(self, role: str | None = None) -> Iterator[Frame]:
        """One ``Frame`` per control step: the control step record joined with the commanded and applied action."""
        spans = episode_spans(self.events())
        starts = sorted((v["start"], k) for k, v in spans.items())
        roles = [role] if role else sorted({s.role for s in self.streams() if s.kind == "control_step"})
        wt = self.write_times()
        for r in roles:
            commanded = {m.log_time_ns: m.data for m in self.messages([commanded_topic(r)])}
            applied = {m.log_time_ns: m.data for m in self.messages([applied_topic(r)])}
            for m in self.messages([control_topic(r)]):
                d = m.data
                t = msgs.stamp_ns(d["header"]["stamp"])
                cmd = commanded.get(t)
                if cmd is None:
                    raise SessionError(f"{r} step {d['step']}: no commanded action at {t}")
                at = msgs.stamp_ns(d["applied_time"])
                app = applied.get(at) if at else None
                vec = lambda j: tuple(j["position"] or j["velocity"])  # noqa: E731
                yield Frame(
                    workspace_id=self.meta.workspace_id, session_id=self.meta.session_id,
                    episode_id=episode_of(spans, starts, t, m.sequence, control_topic(r)), arm=r,
                    step=d["step"], sequence=m.sequence, log_time_ns=t, publish_time_ns=m.publish_time_ns,
                    write_time_ns=wt.get((m.topic, m.sequence)), applied_time_ns=at if app is not None else None,
                    commanded=vec(cmd), applied=vec(app) if app is not None else None,
                    control_source=d["control_source"], takeover_phase=d["takeover_phase"],
                    policy_call_id=d["policy_call_id"] or None,
                    chunk_offset=d["chunk_offset"] if d["chunk_offset"] >= 0 else None, flags=tuple(d["flags"]))


def episode_spans(events: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Episode id -> start, end, end reason, commit data and its start data, read from the events of a session."""
    spans: dict[str, dict[str, Any]] = {}
    for e in events:
        ep = e["episode_id"]
        if ep is None:
            continue
        s = spans.setdefault(ep, {"start": None, "end": None, "reason": None, "commit": None, "start_data": None,
                                  "late": []})
        if e["type"] == "episode_start":
            s["start"], s["start_data"] = e["log_time_ns"], e["data"]
        elif e["type"] == "episode_end":
            s["end"], s["reason"] = e["log_time_ns"], e["data"].get("reason")
        elif e["type"] == "episode_commit":
            s["commit"] = e["data"]
        elif e["type"] == "late_sample_dropped":
            s["late"].append(e["data"])
    return {k: v for k, v in spans.items() if v["start"] is not None}


def episode_of(spans, starts, t: int, seq: int, topic: str) -> str | None:
    i = bisect.bisect_right(starts, (t, "\uffff")) - 1
    if i < 0:
        return None
    ep = starts[i][1]
    s = spans[ep]
    if s["end"] is not None and t > s["end"]:
        return None
    if s["commit"] is not None and seq > s["commit"]["last_sequence"].get(topic, -1):
        return None
    return ep


# ---------------------------------------------------------------- recovery


@dataclass(frozen=True)
class Recovery:
    path: Path  # the new sealed file
    source_sha256: str
    derivation: Derivation
    messages: int
    torn: bool
    skipped: tuple[str, ...] = ()  # messages left out (no channel record), by chunk, and episodes left empty
    incomplete: tuple[str, ...] = ()  # episodes whose span overlaps something left out: indexed as incomplete


def recovered_path(src: Path) -> Path:
    return src.with_name(src.name.removesuffix(".mcap") + ".recovered.mcap")


def _is_recovery_of(path: Path, session_id: str, digest: str) -> bool:
    """A sealed file that is the recovery of these original bytes of this session, by every record that says so."""
    try:
        raw = RawFile(path)
    except Exception:  # noqa: BLE001 - not a readable MCAP file is not a recovery
        return False
    md = dict(raw.metadata)
    return (raw.sealed and md.get(META, {}).get("session_id") == session_id
            and md.get(META_RECOVERY, {}).get("session_id") == session_id
            and md.get(META_RECOVERY, {}).get("source_sha256") == digest)


def _accept_recovery(dst: Path, src: Path, session_id: str, digest: str, want: str) -> None:
    """Take an existing recovered file only if it is, byte for byte, the recovery of these original bytes (``want``
    is the sha256 a fresh recovery gives: recovery is deterministic)."""
    if not _is_recovery_of(dst, session_id, digest) or sha256_file(dst) != want:
        raise SessionError(f"{dst} exists but is not the recovery of {src} (session {session_id}, "
                           f"sha256 {digest[:12]}): refusing to take it for one")


def _clean_dead_parts(dst: Path) -> None:
    """Remove temp files of recoveries whose process is gone. A live process's file is left alone."""
    for p in dst.parent.glob(f"{dst.name}.*.part"):
        try:
            pid = int(p.name[len(dst.name) + 1:].split(".", 1)[0])
            os.kill(pid, 0)
        except ProcessLookupError:
            p.unlink(missing_ok=True)
        except (ValueError, PermissionError):
            pass


def recover_unsealed(src: str | Path, dst: str | Path | None = None) -> Recovery:
    """Stream-read every whole chunk of an unsealed file into a new sealed file. The original is not touched.

    The result is a recorded derivation (operation ``recover_unsealed``, the sha256 of the original bytes, and in
    its params ``recovered_sha256``, the sha256 of the recovered file: what every later read of the copy is checked
    against). It is repeatable: recovery is deterministic, the derivation id comes from the digest, and an existing
    recovered file is reused only when it holds exactly the bytes a fresh recovery gives. A message with no channel
    record is left out and named by chunk (``Recovery.skipped``, ``skipped_chunks`` in the params); the rest of its
    chunk is kept. The log times left out are written into the copy (``META_GAPS``), every episode they overlap is
    named (``Recovery.incomplete``, indexed as incomplete) and one left with no control step is named in ``skipped``.
    """
    src = Path(src)
    dst = Path(dst) if dst else recovered_path(src)
    digest, state = sha256_and_state(src)  # the bytes parsed below are these, checked before anything is published
    raw = RawFile(src)
    if raw.sealed:
        raise SessionError(f"{src} is sealed: nothing to recover")
    meta_rec = dict(raw.metadata).get(META)
    if meta_rec is None:
        raise SessionError(f"{src} has no {META} record: cannot tell which session it is")
    meta = SessionMeta.from_record(meta_rec)
    _clean_dead_parts(dst)
    part = dst.with_name(f"{dst.name}.{os.getpid()}.{secrets.token_hex(4)}.part")  # one per recovery
    incomplete: list[str] = []
    try:
        count, skipped, gaps = _copy_recovered(raw, part, meta.session_id, digest)
        if gaps:  # name what the gaps hit, then write the copy again with that record in it: file and derivation agree
            for ep, left in _gap_episodes(SessionReader(part), gaps).items():
                incomplete.append(ep)
                if left == 0:
                    skipped.append(f"episode {ep} has no control step left: everything it recorded was left out")
            part.unlink()
            again = _copy_recovered(raw, part, meta.session_id, digest,
                                    {"gaps": json.dumps(gaps), "skipped": json.dumps(skipped)})
            if again[0] != count or again[2] != gaps:
                raise SessionError(f"the recovery of {src} came out different twice: not publishing it")
        check_unchanged(src, state)
        os.chmod(part, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        if not _is_recovery_of(part, meta.session_id, digest) or sum(RawFile(part).message_counts.values()) != count:
            raise SessionError(f"the recovery of {src} did not come out sealed and whole: not publishing it")
        made = sha256_file(part)
        try:
            os.link(part, dst)  # no overwrite: the first whole recovery to get here wins
        except FileExistsError:
            _accept_recovery(dst, src, meta.session_id, digest, made)  # an existing one must be these very bytes
    finally:
        part.unlink(missing_ok=True)
    deriv = Derivation(
        workspace_id=meta.workspace_id, id=derived_id("drv", "recover_unsealed", digest),
        created_at=datetime.fromtimestamp(meta.started_at_ns / 1e9, tz=timezone.utc), operation="recover_unsealed",
        params={"messages": count, "torn_tail": raw.torn, "recovered_sha256": made,
                **({"skipped_chunks": list(skipped), "incomplete_episodes": incomplete} if skipped else {})},
        source_ids=[meta.session_id], source_digests={
            meta.session_id: digest}, output_id=meta.session_id, rplat_version=str(rplat.__version__))
    return Recovery(dst, digest, deriv, count, raw.torn, tuple(skipped), tuple(incomplete))


def _copy_recovered(raw: RawFile, part: Path, session_id: str, digest: str,
                    gaps_record: dict[str, str] | None = None) -> tuple[int, list[str], list[tuple[int, int]]]:
    """Write ``raw``'s whole records into ``part``, sealed: every message under its own channel id's channel and
    schema (two channels may share a topic). Returns the message count, what was left out and its log time spans."""
    count, skipped, gaps = 0, [], []
    fw = FileWriter(part, profile="rplat")
    for name, data in raw.metadata:
        fw.metadata(name, data)
    fw.metadata(META_RECOVERY, {"session_id": session_id, "source_sha256": digest, "operation": "recover_unsealed"})
    ids = {cid: fw.channel(c.topic, c.schema_name, c.schema_encoding, c.schema_data, c.message_encoding,
                           c.metadata) for cid, c in sorted(raw.channels.items())}
    for chunk in raw.iter_chunks():
        if chunk.problem is not None and chunk.gap is not None:  # messages with no channel record: left out
            skipped.append(chunk.problem)
            gaps.append(chunk.gap)
        for m in chunk.messages:
            fw.add(ids[m.channel.id], m.log_time, m.publish_time, m.sequence, m.data)
            count += 1
            if m.channel.topic == WRITE_TIMES:
                fw.close_chunk()  # a chunk ends with its WriteTimes record, as the writer made it
    fw.close_chunk()
    if gaps_record is not None:  # only when something was left out: a whole recovery's bytes stay as they were
        fw.metadata(META_GAPS, gaps_record)
    fw.finish()
    return count, skipped, gaps


def gap_overlaps(span: Mapping[str, Any], gaps: Sequence[tuple[int, int]]) -> bool:
    """An episode span (``episode_spans``) overlaps a log time span a recovery left out. No end: open to the last."""
    end = span["end"] if span["end"] is not None else float("inf")
    return any(a <= end and b >= span["start"] for a, b in gaps)


def _gap_episodes(reader: SessionReader, gaps: Sequence[tuple[int, int]]) -> dict[str, int]:
    """Episode id -> control steps left, for each episode a gap overlaps."""
    spans = episode_spans(reader.events())
    hit = {ep: 0 for ep, sp in spans.items() if gap_overlaps(sp, gaps)}
    if hit:
        starts = sorted((v["start"], k) for k, v in spans.items())
        for i in reader.streams():
            if i.kind == "control_step":
                topic = control_topic(i.role)
                for m in reader.messages([topic], decode=False):
                    ep = episode_of(spans, starts, m.log_time_ns, m.sequence, topic)
                    if ep in hit:
                        hit[ep] += 1
    return hit
