"""Reading training frames out of raw sessions, and the model-free loader audit.

``FrameSource`` reads a session once (control steps, commanded actions, measured joints, no images) into numpy
arrays and hands out the frames of one episode window. A *training view* of a dataset revision is its ``train``
episodes' frames with every frame that must never train taken out:

- pause, sync, blend and rewind frames (``NON_TRAINING_PHASES``: a person was moving the arm, not teaching)
- frames the stop latch or System 0 produced (control source ``safety_override``, flag ``stop_latch``)
- frames with no measured state to pair the action with, or a commanded action that is not a finite number
- samples that came after their episode's commit (ADR 0007 drops them from the episode): never a frame's state

Raw frames are read as dicts, not as ``Frame`` records: a recording whose control steps break the ``Frame`` rules
(a ``policy`` step with no call id, as the first sim6 scripted recordings have) must still load, and the audit,
not an exception from the reader, says what is odd about it.

``audit_view`` checks a view without any model: nothing from the held-out set or the eval split, no frame in a
phase that must not train, no non-finite value, the same width and joint names per arm, steps in order, and (when
given) stats that are fresh. It is the gate between a revision and a trainer.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from rplat.data import msgs
from rplat.data.session import (
    SessionReader,
    applied_topic,
    commanded_topic,
    control_topic,
    joint_topic,
)
from rplat.schema.vocab import NON_TRAINING_PHASES

if TYPE_CHECKING:
    from rplat.data.revision import Datasets
    from rplat.schema import DatasetRevision, Episode, NormStats


@dataclass(frozen=True)
class TrainFrame:
    """One arm at one control step as a trainer reads it: measured state in, commanded action out."""

    episode_id: str  # the revision's episode (a derived one when the revision trimmed it)
    arm: str
    step: int
    time_ns: int
    state: tuple[float, ...]
    action: tuple[float, ...]
    control_source: str
    takeover_phase: str
    weight: float = 1.0  # from the revision's mix
    applied: tuple[float, ...] | None = None  # the action System 0 passed on; None when the step has none


def stated_hz(value: Any) -> float | None:
    """A control-step stream's stated rate (``nominal_hz``) as a float, exact, or None when it is missing, not a
    number, not finite or not above 0 (CHI-1014: an episode's rate is what it states, never measured)."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    hz = float(value)
    return hz if math.isfinite(hz) and hz > 0 else None


@dataclass(frozen=True)
class ArmTrack:
    """One arm of one session as arrays, one row per control step in time order."""

    role: str
    joint_names: tuple[str, ...]
    action_names: tuple[str, ...]
    t: np.ndarray  # int64 ns, the control step stamp
    step: np.ndarray  # int64
    action: np.ndarray  # float64 (n, a): the commanded action
    state: np.ndarray  # float64 (n, j): the latest measured joints at or before t, NaN before the first
    phase: tuple[str, ...]
    source: tuple[str, ...]
    stop_latch: np.ndarray  # bool
    skipped: int = 0  # control steps with no commanded action at their stamp
    applied: np.ndarray | None = None  # float64 (n, a): the applied action, NaN where the step has none
    applied_space: str = "joint_position"  # what the applied action's values are (ADR 0008)
    nominal_hz: float | None = None  # the rate the control-step stream states; None when it states none
    commanded_space: str | None = "joint_position"  # the commanded action's space; None when its steps mix spaces

    def window(self, start_ns: int, end_ns: int) -> tuple[int, int]:
        """Row range of the steps stamped inside [start, end]."""
        return int(np.searchsorted(self.t, start_ns, "left")), int(np.searchsorted(self.t, end_ns, "right"))

    def trainable(self, lo: int, hi: int) -> np.ndarray:
        """Boolean mask over rows lo:hi of the frames that may train."""
        n = hi - lo
        ok = np.ones(n, dtype=bool)
        for i in range(n):
            ok[i] = self.phase[lo + i] not in NON_TRAINING_PHASES and self.source[lo + i] != "safety_override"
        ok &= ~self.stop_latch[lo:hi]
        ok &= np.isfinite(self.state[lo:hi]).all(axis=1)
        ok &= np.isfinite(self.action[lo:hi]).all(axis=1)
        return ok


@dataclass(frozen=True)
class SessionTracks:
    session_id: str
    arms: Mapping[str, ArmTrack]
    #: the ``importer`` the session's own ``source_import`` event names (``lerobot_import``), read from the same
    #: bytes as the frames; None for a session with no such event (captured here) or one that names no importer
    importer: str | None = None


def after_commit(reader: SessionReader) -> Callable[[str, int, int], bool]:
    """Whether a message is from inside a committed episode's time range but came after its commit (a ``sequence``
    above the commit's last one for its topic). ADR 0007 drops such a sample from the episode; it never trains,
    even when an exception lets the gate's timestamp check through."""
    import bisect

    from rplat.data.session import episode_spans

    spans = sorted((s["start"], s["end"], dict(s["commit"]["last_sequence"]))
                   for s in episode_spans(reader.events()).values() if s["commit"] is not None and s["end"] is not None)
    starts = [x[0] for x in spans]

    def late(topic: str, t: int, seq: int) -> bool:
        i = bisect.bisect_right(starts, t) - 1
        return i >= 0 and t <= spans[i][1] and seq > spans[i][2].get(topic, -1)

    return late


def read_tracks(path: str | Path) -> SessionTracks:
    reader = SessionReader(path)
    infos = reader.streams()
    roles = sorted({s.role for s in infos if s.kind == "control_step" and s.role})
    names = {(s.kind, s.role): s.names for s in infos}
    hz = {s.role: s.nominal_hz for s in infos if s.kind == "control_step"}
    late = after_commit(reader)
    arms: dict[str, ArmTrack] = {}
    for r in roles:
        jt, jv = [], []
        for m in reader.messages([joint_topic(r)]):
            if late(m.topic, m.log_time_ns, m.sequence):
                continue
            jt.append(m.log_time_ns)
            jv.append(list(m.data["position"]))
        cmd: dict[int, list[float]] = {}
        cmd_spaces: set[str] = set()
        for m in reader.messages([commanded_topic(r)]):
            if late(m.topic, m.log_time_ns, m.sequence):
                continue
            d = m.data
            cmd[m.log_time_ns] = list(d["position"] or d["velocity"])
            cmd_spaces.add("joint_position" if d["position"] else "joint_velocity")
        app: dict[int, list[float]] = {}
        app_space = "joint_position"
        for m in reader.messages([applied_topic(r)]):
            if late(m.topic, m.log_time_ns, m.sequence):
                continue
            d = m.data
            app[m.log_time_ns] = list(d["position"] or d["velocity"])
            app_space = "joint_position" if d["position"] else "joint_velocity"
        rows = []
        skipped = 0
        for m in reader.messages([control_topic(r)]):
            if late(m.topic, m.log_time_ns, m.sequence):
                continue
            d = m.data
            t = msgs.stamp_ns(d["header"]["stamp"])
            a = cmd.get(t)
            if a is None:
                skipped += 1
                continue
            at = msgs.stamp_ns(d["applied_time"]) if d.get("applied_time") else 0
            rows.append((t, d["step"], a, d["takeover_phase"], d["control_source"], "stop_latch" in d["flags"],
                         app.get(at) if at else None))
        rows.sort(key=lambda x: (x[0], x[1]))
        n_j = len(names.get(("joint_states", r), ())) or (len(jv[0]) if jv else 0)
        n_a = len(rows[0][2]) if rows else len(names.get(("action_commanded", r), ()))
        t = np.array([x[0] for x in rows], dtype=np.int64)
        state = np.full((len(rows), n_j), np.nan)
        if jt and rows:
            jt_a = np.array(jt, dtype=np.int64)
            order = np.argsort(jt_a, kind="stable")
            jt_a, jv_a = jt_a[order], np.array(jv, dtype=np.float64)[order]
            idx = np.searchsorted(jt_a, t, "right") - 1
            ok = idx >= 0
            state[ok] = jv_a[idx[ok]]
        applied = np.full((len(rows), n_a), np.nan)
        for i, x in enumerate(rows):
            if x[6] is not None and len(x[6]) == n_a:
                applied[i] = x[6]
        arms[r] = ArmTrack(
            role=r, joint_names=tuple(names.get(("joint_states", r), ())) or tuple(f"j{i}" for i in range(n_j)),
            action_names=tuple(names.get(("action_commanded", r), ())) or tuple(f"a{i}" for i in range(n_a)),
            t=t, step=np.array([x[1] for x in rows], dtype=np.int64),
            action=np.array([x[2] for x in rows], dtype=np.float64).reshape(len(rows), n_a), state=state,
            phase=tuple(x[3] for x in rows), source=tuple(x[4] for x in rows),
            stop_latch=np.array([x[5] for x in rows], dtype=bool), skipped=skipped, applied=applied,
            applied_space=app_space, nominal_hz=hz.get(r),
            commanded_space=next(iter(cmd_spaces)) if len(cmd_spaces) == 1 else None)
    return SessionTracks(reader.meta.session_id, arms, _importer(reader))


def _importer(reader: SessionReader) -> str | None:
    """The ``importer`` named by the session's ``source_import`` event (``rplat.data.index.IMPORT_EVENT``), or None:
    no such event, several, or an importer that is not a non-blank string. Stated in the file, never guessed."""
    found = [e for e in reader.events() if e.get("type") == "source_import"]
    if len(found) != 1 or not isinstance(found[0].get("data"), dict):
        return None
    got = found[0]["data"].get("importer")
    return got.strip() if isinstance(got, str) and got.strip() else None


FileKey = tuple[int, int, int, int, int]


def file_key(path: str | Path) -> FileKey:
    """What says a file's bytes have not changed since it was last hashed: size, mtime, ctime, inode and device.
    A user can set mtime but not ctime, and any write, chmod or utime moves ctime; a replaced file has another
    inode. A file whose key moved is hashed again before it is trusted."""
    st = Path(path).stat()
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev)


class RawFileChanged(ValueError):
    """The bytes read are not the bytes that were checked: their hash is not the one expected."""


_CACHE: "OrderedDict[tuple[str, FileKey], tuple[str, SessionTracks]]" = OrderedDict()  # (path, key) -> sha, tracks
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 8


def _parse(data: bytes) -> SessionTracks:
    """Tracks of exactly these bytes: parsed from a private copy, so nothing that happens to the file on disk
    afterwards, or while it is read, can change what was parsed."""
    import os
    import tempfile

    fd, tmp = tempfile.mkstemp(suffix=".mcap", prefix="rplat-tracks-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return read_tracks(tmp)
    finally:
        os.unlink(tmp)


def cached_tracks(path: str | Path, sha256: str | None = None) -> SessionTracks:
    """The tracks of a raw file, read once per file state (a small per-process cache keyed by path and
    ``file_key``, holding the sha256 of the bytes that were parsed).

    With ``sha256`` (what a check verified) the frames are those of bytes with exactly that hash, or
    ``RawFileChanged``: the file is read into memory, hashed, and those very bytes are parsed, so there is no gap
    between the hash and the parse for a replaced or edited file to slip through. A file whose key moved since it
    was parsed is read and hashed again."""
    import hashlib

    p = Path(path)
    ck = (str(p.resolve()), file_key(p))
    with _CACHE_LOCK:
        hit = _CACHE.get(ck)
        if hit is not None:
            _CACHE.move_to_end(ck)
    if hit is None:
        data = p.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if sha256 is not None and got != sha256:
            raise RawFileChanged(f"raw file {p.name} does not hold the checked bytes (sha256 {got[:12]}, checked "
                                 f"{sha256[:12]}): not reading it")
        hit = (got, _parse(data))
        if file_key(p) == ck[1]:  # the key held while the bytes were read: they are the bytes with this key
            with _CACHE_LOCK:
                _CACHE[ck] = hit
                while len(_CACHE) > _CACHE_MAX:
                    _CACHE.popitem(last=False)
    if sha256 is not None and hit[0] != sha256:
        raise RawFileChanged(f"raw file {p.name} does not hold the checked bytes (sha256 {hit[0][:12]}, checked "
                             f"{sha256[:12]}): not reading it")
    return hit[1]


class FrameSource:
    """Frames of episodes, read from the raw files named by ``sessions`` (session id -> path). ``expect`` pins a
    session to the sha256 of the bytes that were checked: frames come only from bytes with that hash."""

    def __init__(self, sessions: Mapping[str, str | Path], expect: Mapping[str, str] | None = None):
        self.sessions = dict(sessions)
        self.expect = dict(expect or {})

    def tracks(self, session_id: str) -> SessionTracks:
        path = self.sessions.get(session_id)
        if path is None:
            raise KeyError(f"no raw file given for session {session_id}")
        return cached_tracks(path, self.expect.get(session_id))

    @staticmethod
    def window(ep: "Episode") -> tuple[int, int]:
        if ep.start_time_ns is None or ep.end_time_ns is None:
            raise ValueError(f"episode {ep.id} has no time window, so no frames can be read for it")
        return ep.start_time_ns, ep.end_time_ns

    def arrays(self, ep: "Episode") -> dict[str, tuple[ArmTrack, int, int, np.ndarray]]:
        """Per arm: the track, the row range of the episode window and the mask of rows that may train."""
        start, end = self.window(ep)
        tr = self.tracks(ep.session_id)
        out = {}
        for role, arm in tr.arms.items():
            if ep.arms and role not in ep.arms:
                continue
            lo, hi = arm.window(start, end)
            out[role] = (arm, lo, hi, arm.trainable(lo, hi))
        return out

    def frames(self, ep: "Episode", weight: float = 1.0) -> Iterator[TrainFrame]:
        for role, (arm, lo, hi, ok) in self.arrays(ep).items():
            for k in np.nonzero(ok)[0]:
                i = lo + int(k)
                ap = arm.applied[i] if arm.applied is not None and np.isfinite(arm.applied[i]).all() else None
                yield TrainFrame(ep.id, role, int(arm.step[i]), int(arm.t[i]), tuple(arm.state[i].tolist()),
                                 tuple(arm.action[i].tolist()), arm.source[i], arm.phase[i], weight,
                                 None if ap is None else tuple(ap.tolist()))


# ---------------------------------------------------------------- training view


@dataclass(frozen=True)
class PinnedEpisode:
    """What a view reads of an episode, copied when the view is built: exactly the digest's ``VIEW_FIELDS`` for
    episodes. Frozen, with tuples only, so nothing done to the record it came from changes what the view reads."""

    id: str
    session_id: str
    arms: tuple[str, ...]
    start_time_ns: int | None
    end_time_ns: int | None
    source: str

    @classmethod
    def of(cls, ep: Any, source: str | None = None) -> "PinnedEpisode":
        """``source`` is the one every reader uses (``rplat.data.revision.episode_source``); the record's own when
        none is given."""
        return cls(id=str(ep.id), session_id=str(ep.session_id), arms=tuple(ep.arms or ()),
                   start_time_ns=ep.start_time_ns, end_time_ns=ep.end_time_ns,
                   source=str(ep.source if source is None else source))


class TrainingView:
    """The train episodes of a revision as frames, behind the revision checks. Build it with ``training_view``.

    Each raw file must hold the bytes the index recorded (``Datasets.raw_problem``, refused here otherwise), and
    every read is pinned to that hash: the bytes are hashed as they are read and only those bytes are parsed, so a
    file replaced after any check is refused, never read.

    The view serves only its own episodes, the revision's train split, each pinned when the view is built
    (``PinnedEpisode``: window, arms, session, source). A record passed in is used only for its id. The pinned
    source is ``episode_source``: generated when any stored marker says so (``generated_reason``), so the mix weight
    and every reader of the view (the demo check of ``twin generate``, exports) see generated data as generated.

    Refusals at use bind every read, from the next episode boundary: at the start of every episode read
    (``frames`` moving to the next episode, ``episode_frames``, ``len``) the episode is checked again, fresh
    against the index and the meta store (``use_problem``, no cache), for refusing flags and held-out locks,
    and refused with ``RevisionRefused``. An episode whose read already started finishes its frames; if a
    refusal landed while it was read, that is recorded as a ``dataset_refused`` event naming the episode and the
    refusal, so an audit finds it. The record is made however the read ends (run to the end, closed early,
    collected, or stopped by an exception in the consumer), whenever at least one frame of the episode was
    served. ``len`` serves no frames, so it refuses a refused episode but records nothing."""

    def __init__(self, ds: "Datasets", revision: "DatasetRevision", episodes: Sequence["Episode"]):
        from rplat.data.revision import RevisionRefused, generated_reason

        self.ds = ds
        self.revision = revision
        seen: dict[str, str | None] = {}

        def source(ep: Any) -> str:  # ``episode_source``, with the record's own source when nothing says generated
            try:
                return "generated" if generated_reason(ds, ep.id, seen) else str(ep.source)
            except KeyError:
                return str(ep.source)  # in no store: ``use_problem`` refuses it before any frame is read

        self.episodes = tuple(PinnedEpisode.of(e, source(e)) for e in episodes)
        self._by_id = {e.id: e for e in self.episodes}
        sids = sorted({e.session_id for e in self.episodes})
        problems = [x for x in (ds.raw_problem(s) for s in sids) if x]
        if problems:
            raise RevisionRefused(problems)
        self.source = FrameSource({s: ds.session_path(s) for s in sids},
                                  expect={s: ds.expected_sha256(s) for s in sids})

    def weight(self, ep: "Episode") -> float:
        """The mix weight of the episode's source. A revision with no mix weighs everything 1; one with a mix has
        a weight for every source it trains on, and a source missing from it is an error, not a 1."""
        mix = self.revision.mix
        if not mix:
            return 1.0
        if ep.source not in mix:
            raise ValueError(f"episode {ep.id} has source {ep.source}, which the revision's mix has no weight for")
        return float(mix[ep.source])

    def _own(self, ep: "Episode | PinnedEpisode | str") -> PinnedEpisode:
        """The view's pinned record of ``ep``, checked for use now; anything else is refused."""
        from rplat.data.revision import RevisionRefused, use_problem

        eid = ep if isinstance(ep, str) else ep.id
        mine = self._by_id.get(eid)
        if mine is None:
            raise RevisionRefused([f"episode {eid} is not a train episode of revision {self.revision.id}: the view "
                                   "serves only its own"])
        why = use_problem(self.ds, self.revision, eid)
        if why:
            raise RevisionRefused([why])
        return mine

    def _read(self, mine: PinnedEpisode) -> Iterator[TrainFrame]:
        """The frames of one checked episode. However the read ends (exhausted, closed early, collected, or an
        exception from the consumer), if at least one frame was served and a refusal has landed since the check,
        that is recorded as one ``dataset_refused`` event."""
        from rplat.data.revision import log_refusal, use_problem

        served = 0
        try:
            for f in self.source.frames(mine, self.weight(mine)):
                served += 1
                yield f
        finally:
            if served:
                why = use_problem(self.ds, self.revision, mine.id)
                if why:
                    log_refusal(self.ds, self.revision.workspace_id, why, revision=self.revision.id,
                                episode_id=mine.id, frames_served=served,
                                read=f"{served} frame(s) served: the refusal landed while they were read, it binds "
                                     "from the next episode")

    def frames(self) -> Iterator[TrainFrame]:
        for e in self.episodes:
            yield from self._read(self._own(e))

    def episode_frames(self, ep: "Episode | PinnedEpisode | str") -> list[TrainFrame]:
        """The frames of one of the view's episodes, inside the window pinned when the view was built."""
        return list(self._read(self._own(ep)))

    def __len__(self) -> int:
        """How many frames the view would serve. Each episode is checked for use before it is counted, so a
        refused episode refuses ``len`` too. Counting serves no frames, so no training data is used and a refusal
        landing during a count is not recorded (only reads that served frames are)."""
        return sum(int(ok.sum()) for e in self.episodes for (_, _, _, ok) in self.source.arrays(self._own(e)).values())


def training_view(ds: "Datasets", revision: "DatasetRevision", *, check: bool = True) -> TrainingView:
    """The training view of ``revision``. ``check`` (the default) runs the revision checks first and raises
    ``RevisionRefused`` for a changed revision, a held-out episode, a flagged one or one whose licence nobody has
    decided (ADR 0016). Every episode read checks again (``use_problem``), whatever ``check`` says."""
    from rplat.data.revision import RevisionRefused, check_revision, train_episode_ids, training_licence_problems

    ds.refresh()  # flags and windows are read fresh, never from an earlier look
    if check:
        check_revision(ds, revision)
        undecided = training_licence_problems(ds, revision)
        if undecided:
            raise RevisionRefused(undecided)
    return TrainingView(ds, revision, [ds.episode(i) for i in train_episode_ids(revision)])


# ---------------------------------------------------------------- audit


@dataclass(frozen=True)
class AuditFinding:
    check: str
    message: str
    episode_id: str | None = None


@dataclass
class AuditReport:
    revision_id: str
    findings: list[AuditFinding] = field(default_factory=list)
    episodes: int = 0
    frames: int = 0
    dropped_frames: int = 0  # in the train windows but never trainable
    exports: list[dict[str, Any]] = field(default_factory=list)  # export grants and withdrawals: a record, no finding

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {"revision_id": self.revision_id, "ok": self.ok, "episodes": self.episodes, "frames": self.frames,
                "dropped_frames": self.dropped_frames,
                "findings": [{"check": f.check, "message": f.message, "episode_id": f.episode_id}
                             for f in self.findings],
                "exports": list(self.exports)}

    def render(self) -> str:
        from rplat.data.revision import render_exports

        head = (f"revision {self.revision_id}: audit {'pass' if self.ok else 'FAIL'} "
                f"({self.episodes} episodes, {self.frames} frames, {self.dropped_frames} never train)")
        return "\n".join([head, *(f"  {f.check}: {f.message}" + (f" [{f.episode_id}]" if f.episode_id else "")
                                  for f in self.findings), *render_exports(self.exports)])


def audit_view(ds: "Datasets", revision: "DatasetRevision", *, stats: "NormStats | None" = None,
               recompute_stats: bool = False) -> AuditReport:
    """Audit what a trainer would read from ``revision``, without a model. Returns a report; it does not raise
    for a finding. A revision the checks refuse outright (changed, held-out episode, flagged episode) shows as
    one ``revision`` finding."""
    from rplat.data.revision import RevisionRefused, check_revision, root_of, train_episode_ids

    from rplat.data.revision import export_permissions

    rep = AuditReport(revision.id, exports=export_permissions(ds, revision))
    try:
        check_revision(ds, revision)
    except RevisionRefused as e:
        rep.findings.extend(AuditFinding("revision", r) for r in e.reasons)
        return rep
    from rplat.data.revision import training_licence_problems

    rep.findings.extend(AuditFinding("rights", r) for r in training_licence_problems(ds, revision))
    eval_ids = set(revision.episodes_in("eval"))
    eval_sessions = {ds.episode(i).session_id for i in eval_ids}
    eval_roots = {root_of(ds, i) for i in eval_ids}
    view = TrainingView(ds, revision, [ds.episode(i) for i in train_episode_ids(revision)])
    if not view.episodes:
        rep.findings.append(AuditFinding("train", "the revision has no training episodes"))
    widths: dict[str, tuple[int, int]] = {}
    columns: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for ep in view.episodes:
        rep.episodes += 1
        if ep.id in eval_ids or ep.session_id in eval_sessions or root_of(ds, ep.id) in eval_roots:
            rep.findings.append(AuditFinding("split", "an eval episode, its origin or its session is in the "
                                             "training view", ep.id))
        try:
            arrays = view.source.arrays(ep)
        except (KeyError, ValueError, OSError) as e:
            rep.findings.append(AuditFinding("read", str(e), ep.id))
            continue
        n = 0
        for role, (arm, lo, hi, ok) in arrays.items():
            rows = np.nonzero(ok)[0] + lo
            n += len(rows)
            rep.dropped_frames += (hi - lo) - len(rows)
            if len(rows) == 0:
                continue
            for i in rows[:: max(1, len(rows) // 64)]:  # a spread of rows is enough for the phase check
                if arm.phase[i] in NON_TRAINING_PHASES:
                    rep.findings.append(AuditFinding("phase", f"a {arm.phase[i]} frame reached the view", ep.id))
            w = (arm.state.shape[1], arm.action.shape[1])
            if widths.setdefault(role, w) != w:
                rep.findings.append(AuditFinding("width", f"{role} has state/action width {w}, "
                                                 f"other episodes {widths[role]}", ep.id))
            cols = (arm.joint_names, arm.action_names)
            if columns.setdefault(role, cols) != cols:
                rep.findings.append(AuditFinding("columns", f"{role} has joints {list(cols[0])}, other episodes "
                                                 f"{list(columns[role][0])}: one column would mix joints", ep.id))
            if not np.isfinite(arm.action[rows]).all():
                rep.findings.append(AuditFinding("finite", f"{role} has a non-finite action", ep.id))
            if len(rows) > 1 and not (np.diff(arm.step[rows]) > 0).all():
                rep.findings.append(AuditFinding("order", f"{role} steps are not strictly increasing", ep.id))
        rep.frames += n
        if n == 0:
            rep.findings.append(AuditFinding("frames", "no trainable frame in this episode", ep.id))
    if stats is not None:
        from rplat.data.stats import StaleStats, verify_stats

        try:
            verify_stats(ds, stats, revision, recompute=recompute_stats)
        except StaleStats as e:
            rep.findings.append(AuditFinding("stats", str(e)))
    return rep
