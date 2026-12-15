"""Shared body of the rollout and watch data sources: episodes read back from recorded, indexed, gated sessions.

A policy that runs on its own (rollout) or under a person's eye (watch) is recorded by the station as a raw session.
These sources hand such episodes on as ``SourceEpisode`` so they can be mixed into another dataset. They add nothing
the platform does not already check, and they let nothing through that a check would stop:

- the session must be sealed, be in the index, and its file must still hold the bytes the index hashed;
- the integrity gate must pass on it (a recorded exception does not count here: it is read as a failure);
- an episode must be in the index with no validity flag at all, and complete;
- rights are carried, never made. Each episode keeps the rights the index holds for its origin (licence, owner,
  restrictions, so an unknown licence stays unknown and a person's licence decision is kept); where a session
  combines episodes the index applies the most restrictive claim. This source never names a licence itself;
- lineage is carried: a policy step keeps its ``policy_call_id`` and ``chunk_offset`` (in the frame's observations,
  see ``rplat.data.source_ingest``), so a copy written through the sink reads back with its lineage;
- every frame must be an autonomous step by the policy, a planner or a script. A takeover, pause, sync, blend or
  rewind phase, a human step or a stop latch drops the whole episode, because ``SourceFrame`` cannot carry the
  phase and an intervention must never be hidden by a hand-over.

Why a session is skipped or an episode dropped is kept in ``skipped``, so nothing disappears silently.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar

from rplat.slots import DataSource, SourceEpisode, SourceFrame

AUTONOMOUS_SOURCES = frozenset({"policy", "planner", "scripted_skill"})


class RecordedSessions(DataSource):
    """Episodes of recorded autonomous sessions. Subclasses name the session modes they take."""

    CAPABILITIES = frozenset({"actions", "rights"})
    MODES: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, sessions: str | Path | Sequence[str | Path], index: str | Path, role: str | None = None):
        if isinstance(sessions, (str, Path)) and Path(sessions).is_dir():
            paths = sorted(p for p in Path(sessions).glob("*.mcap") if not p.name.endswith(".recovered.mcap"))
        else:
            paths = [Path(p) for p in ([sessions] if isinstance(sessions, (str, Path)) else sessions)]
        self.paths = paths
        self.index_dir = Path(index)
        self.role = role
        self.skipped: dict[str, str] = {}

    def episodes(self, limit: int) -> Iterator[SourceEpisode]:
        if limit <= 0:
            return
        from rplat.data.index import Index

        idx = Index(self.index_dir)
        n = 0
        self.skipped = {}
        for path in self.paths:
            for ep in self._session(path, idx):
                yield ep
                n += 1
                if n >= limit:
                    return

    def _skip(self, what: str, why: str) -> None:
        self.skipped[what] = why

    def _session(self, path: Path, idx: Any) -> Iterator[SourceEpisode]:
        import numpy as np

        from rplat.data.gate import gate_session
        from rplat.data.index import rights_claim
        from rplat.data.session import SessionError, SessionReader, commanded_topic, joint_topic, sha256_file
        from rplat.data.source_ingest import LINEAGE_CALL, LINEAGE_OFFSET

        try:
            reader = SessionReader(path)
        except (SessionError, OSError, ValueError) as e:
            self._skip(path.name, f"unreadable: {e}")
            return
        meta = reader.meta
        if not reader.sealed:
            return self._skip(path.name, "unsealed: use the recovered copy through the index")
        if meta.mode not in self.MODES:
            return self._skip(path.name, f"mode {meta.mode!r}, this source takes {sorted(self.MODES)}")
        try:
            row = idx.session(meta.session_id)
        except KeyError:
            return self._skip(path.name, "not in the index")
        if row.raw_sha256 != sha256_file(path):
            return self._skip(path.name, "the file's bytes differ from the hash the index recorded")
        report = gate_session(path)
        if not report.passed:
            return self._skip(path.name, "failed the integrity gate: " + ", ".join(c.name for c in report.failed))
        arms = sorted({s.role for s in reader.streams() if s.kind == "control_step" and s.role})
        role = self.role or (arms[0] if len(arms) == 1 else None)
        if role is None or role not in arms:
            return self._skip(path.name, f"arms {arms}: name one with role=")
        names = next(s.names for s in reader.streams() if s.kind == "control_step" and s.role == role)
        joints = {m.log_time_ns: m.data["position"] for m in reader.messages([joint_topic(role)])}
        commanded = {m.log_time_ns: m.data["position"] for m in reader.messages([commanded_topic(role)])}
        indexed = {e.id: e for e in idx.episodes(meta.session_id)}
        by_ep: dict[str, list[Any]] = {}
        try:
            for f in reader.frames(role):
                if f.episode_id is not None:
                    by_ep.setdefault(f.episode_id, []).append(f)
        except Exception as e:  # noqa: BLE001 - a step that is not a valid frame makes the whole session unreadable
            return self._skip(path.name, f"a control step is not a valid frame: {type(e).__name__}")
        for ep_id, frames in by_ep.items():
            rec = indexed.get(ep_id)
            tag = f"{path.name}:{ep_id}"
            if rec is None:
                self._skip(tag, "not in the index")
            elif rec.validity_flags:
                self._skip(tag, f"flagged {list(rec.validity_flags)}")
            elif any(f.control_source not in AUTONOMOUS_SOURCES or f.takeover_phase != "autonomous" or f.flags
                     for f in frames):
                self._skip(tag, "not autonomous throughout (a person, a takeover phase or a flag)")
            elif any(not joints.get(f.log_time_ns) or not commanded.get(f.log_time_ns) for f in frames):
                self._skip(tag, "a step has no measured joints or no position command")
            else:
                yield SourceEpisode(
                    source=rec.source,
                    frames=tuple(SourceFrame(time_ns=f.log_time_ns,
                                             observations={f"{role}/joint_states": np.asarray(joints[f.log_time_ns]),
                                                           **({LINEAGE_CALL: f.policy_call_id,
                                                               LINEAGE_OFFSET: f.chunk_offset}
                                                              if f.policy_call_id is not None else {})},
                                             control_source=f.control_source,
                                             action=tuple(float(x) for x in commanded[f.log_time_ns]))
                                 for f in frames),
                    action_names=tuple(f"{role}/{j}" for j in names), task=rec.task_id or "",
                    rights=rights_claim(rec.rights, origin=f"session:{meta.session_id}", revision=row.raw_sha256 or ""))


def write_fixture(workdir: Path, mode: str, *, sessions: int = 2, episodes: int = 2) -> tuple[Path, Path]:
    """Recorded autonomous sessions of ``mode`` and their index, for the conformance run and the tests."""
    from rplat.data.index import Index
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.schema import new_id

    raw, index = Path(workdir) / "sessions", Path(workdir) / "index"
    raw.mkdir(parents=True, exist_ok=True)
    idx = Index(index)
    ws, sta, snap = new_id("ws"), new_id("sta"), new_id("snap")
    step_ns = 33_000_000
    for s in range(sessions):
        t = [1_800_000_000_000_000_000 + s * 10**12]
        meta = SessionMeta(session_id=new_id("ses"), workspace_id=ws, station_id=sta, snapshot_id=snap,
                           snapshot_digest="ab" * 32, mode=mode, started_at_ns=t[0])
        w = SessionWriter(raw / f"{meta.session_id}.mcap", meta, clock_ns=lambda: t[0], commit_wait_s=0.0)
        w.add_arm("follower", ("shoulder_pan", "elbow_flex", "gripper"), 30.0)
        n = 0
        for _ in range(episodes):
            w.begin_episode(new_id("ep"), source="sim", t_ns=t[0])
            call = new_id("pc")
            for i in range(10):
                t[0] += step_ns
                q = [0.05 * (n + i)] * 3
                w.joint_states("follower", t[0], q)
                w.action_commanded("follower", t[0], [x + 0.01 for x in q])
                w.control_step("follower", t[0], n + i, control_source="policy", takeover_phase="autonomous",
                               policy_call_id=call, chunk_offset=i)
            n += 10
            w.end_episode(t_ns=t[0])
            t[0] += step_ns
            w.joint_states("follower", t[0], [0.0] * 3)
            w.poll()
        w.close()
        idx.ingest(raw / f"{meta.session_id}.mcap")
    return raw, index
