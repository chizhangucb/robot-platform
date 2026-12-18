"""Agent-authored motion: a reviewed, hashed artifact bound to one station and its calibration (C08).

An agent writes a motion (``parse_source``: an arm, its joints, joint waypoints in radians, a speed, an optional one
line note). ``submit`` turns it into an artifact: one canonical JSON document holding the motion, the station it is
bound to, that station's current calibration, the agent's key id and when, content-addressed by its sha256 (the
artifact's id) and stored write-once in the blob store under ``agent_motion/<workspace>/<sha256>.json``, the way a
trained checkpoint is (``rplat.improve.checkpoint``). A person then reviews exactly those bytes (``review``), and
only then can it run (``run_motion``). Nothing in this module writes to an arm: a run is a plan of one scripted skill
through ``rplat.agent.cell.run_plan_session``, the cell's own path (System 0 for every command, one recorded,
indexed session; only a simulated station).

How it holds:

1. **The bytes are the artifact.** Every reader (review, run, show) reads the blob once, hashes those bytes, refuses
   them unless the hash is the id asked for and the submit record names it, and parses only those bytes. A review
   records the sha256 it read. A run counts only approvals of the very sha256 it read, so one byte changed after a
   review is a different artifact that nobody reviewed.
2. **Bound to a station and its calibration.** The binding (station id, the current snapshot, every calibration
   digest in it) is inside the hashed bytes. A run checks it against the station now: the station's id, the current
   snapshot's calibrations and the device's own calibration. Any change voids it; to run again the motion is
   submitted again (new bytes, a new sha256, bound to the calibration now) and a person reviews the new artifact.
3. **A person reviews it.** The reviewer is a live person member of the workspace whose roles may start motion
   on that station: ``session:start`` assigned to it, or on a simulated station ``sim:run`` or ``station:assign``.
   Never an agent: an agent member, a shell holding an agent key (``RPLAT_AGENT_KEY``), or nobody at all is
   refused. A run checks every approver again, and any rejection of those bytes refuses it.
4. **Dry-run first.** ``submit`` dry-runs the motion (``rplat.agent.dryrun``) and stores nothing unless it passes; a
   run dry-runs it again against the station's limits now, before anything moves.
5. **Checked last once armed, and while it runs** (``RunChecks``). The reviews of exactly these bytes, the binding
   and the station's enrolment are read again before the session is made, then once more as the final check, after
   System 0 has armed and before its first command (the loop's ``on_armed``: on sim time nothing between that check
   and the command waits), again at the motion's first policy call, and every ``RECHECK_S`` of station time while
   it runs (the loop's ``tick_guard``). Anything off after arming stops the motion by setting the station's stop
   latch (the normal stop path: latched, the session sealed and indexed, ADR 0007), with the check's reason; caught
   by the final check, no command went out and the run is refused. The run record names the approvals the final
   check accepted.
6. **No new path to the arm.** A run is a plan run on the cell's path: the station check, System 0, the start pose
   gate, the session file and the index, a stop latching and sealing as in any session (ADR 0007). Agents never
   start real motion (ADR 0005, ADR 0021): a real robot is refused before anything moves, and no start token is made,
   held or passed here. The station config's robot must be the arm the station is enrolled with.

Records (meta ``Event`` rows, no schema change): ``agent_motion_submitted`` (id derived from workspace and sha256),
``agent_motion_reviewed``, ``agent_motion_run`` and ``agent_motion_refused`` (every refusal, with its stage and
reason). Model text (the note, a key or value the agent wrote) reaches a person only through ``fence.shown``.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rplat.agent.fence import digest_of, flat, one_line, shown
from rplat.agent.permissions import Refused

FORMAT = "rplat.agent_motion"
ARTIFACT_FORMAT = "rplat.agent_motion_artifact"
VERSION = 1
MAX_BYTES = 64 * 1024  # of a motion source and of an artifact
MAX_WAYPOINTS = 256
MAX_JOINTS = 32
MAX_NOTE = 500
MAX_SPEED = 10.0  # rad/s, a sanity bound only: the dry run holds a motion to the station's own limits
SUBMIT_LEVEL = "R1"  # writing a motion plans; nothing moves
MOTION_SKILL = "agent_motion"
PLANNER_ADAPTER = "agent_motion"
PLANNER_VERSION = "agent_motion@1"
BLOB_PREFIX = "agent_motion"
#: while a motion runs, its reviews, binding and enrolment are read again at least this often (station time)
RECHECK_S = 0.25
EV_SUBMITTED = "agent_motion_submitted"
EV_REVIEWED = "agent_motion_reviewed"
EV_RUN = "agent_motion_run"
EV_REFUSED = "agent_motion_refused"
DECISIONS = ("approved", "rejected")
#: on a simulated station, besides session:start on that very station: running sims, or assigning stations (an
#: admin, who may give itself session:start there; refusing it buys nothing)
REVIEW_SIM_PERMISSIONS = ("sim:run", "station:assign")
AGENT_KEY_ENV = "RPLAT_AGENT_KEY"
SOURCE_KEYS = frozenset({"format", "version", "station", "arm", "joints", "units", "speed", "waypoints", "note"})
ARTIFACT_KEYS = frozenset({"format", "version", "workspace_id", "station", "station_id", "binding", "author",
                           "submitted_at_ns", "source_sha256", "motion"})
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class MotionRefused(Refused):
    """Agent motion that will not be stored, reviewed or run, with why. Nothing moved."""

    def __init__(self, message: str, dry_run: Any = None):
        super().__init__(message)
        self.dry_run = dry_run


# ---------------------------------------------------------------- reading bytes


class _Duplicate(ValueError):
    pass


def _strict_json(data: Any, what: str) -> Any:
    """JSON from exactly ``data``: UTF-8, at most ``MAX_BYTES``, no repeated key, no NaN or Infinity."""
    if not isinstance(data, (bytes, bytearray)):
        raise MotionRefused(f"{what} must be bytes, got {type(data).__name__}")
    if len(data) > MAX_BYTES:
        raise MotionRefused(f"{what} is {len(data)} bytes, more than {MAX_BYTES}")
    try:
        text = bytes(data).decode("utf-8")
    except UnicodeDecodeError as e:
        raise MotionRefused(f"{what} is not UTF-8 (byte {e.start})") from None

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in items:
            if k in out:
                raise _Duplicate(k)
            out[k] = v
        return out

    def constant(c: str) -> Any:
        raise ValueError(f"{c} is not a number JSON allows")

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except _Duplicate as e:
        raise MotionRefused(f"{what} names the key {shown(e.args[0])} twice") from None
    except RecursionError:
        raise MotionRefused(f"{what} nests too deep") from None
    except ValueError as e:
        raise MotionRefused(f"{what} is not JSON: {shown(str(e))}") from None


def sha256_hex(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(bytes(data)).hexdigest()


def _number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _keys(doc: Any, allowed: frozenset[str], required: frozenset[str], what: str) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise MotionRefused(f"{what} must be a JSON object")
    unknown = sorted(set(doc) - allowed)
    if unknown:
        listed = ", ".join(shown(k, 40) for k in unknown[:5])
        raise MotionRefused(f"{what} has unknown keys {listed}{' and more' if len(unknown) > 5 else ''}; known: "
                            f"{', '.join(sorted(allowed))}")
    missing = sorted(required - set(doc))
    if missing:
        raise MotionRefused(f"{what} does not state {', '.join(missing)}")
    return doc


def check_motion(doc: Any) -> dict[str, Any]:
    """The motion in its normal form, or ``MotionRefused`` naming the first fault. Every string here may be model
    text, so a reason quotes it through ``shown``."""
    d = _keys(doc, SOURCE_KEYS, SOURCE_KEYS - {"note"}, "the motion")
    if d["format"] != FORMAT:
        raise MotionRefused(f"the motion's format is {shown(d['format'], 60)}, not {FORMAT!r}")
    if isinstance(d["version"], bool) or d["version"] != VERSION or not isinstance(d["version"], int):
        raise MotionRefused(f"the motion's version is {shown(d['version'], 20)}, this build reads {VERSION}")
    for k in ("station", "arm"):
        if not isinstance(d[k], str) or not _NAME.match(d[k]):
            raise MotionRefused(f"the motion's {k} {shown(d[k], 70)} is not a name (letters, digits, _ . -)")
    joints = d["joints"]
    if not isinstance(joints, list) or not 1 <= len(joints) <= MAX_JOINTS:
        raise MotionRefused(f"the motion's joints must be a list of 1 to {MAX_JOINTS} names")
    for j in joints:
        if not isinstance(j, str) or not _NAME.match(j):
            raise MotionRefused(f"the motion's joint {shown(j, 70)} is not a name")
    if len(set(joints)) != len(joints):
        raise MotionRefused("the motion names a joint twice")
    if d["units"] != "rad":
        raise MotionRefused(f"the motion's units are {shown(d['units'], 20)}; joint waypoints are in 'rad'")
    if not _number(d["speed"]) or not 0 < d["speed"] <= MAX_SPEED:
        raise MotionRefused(f"the motion's speed {shown(d['speed'], 30)} must be a number in (0, {MAX_SPEED}] rad/s")
    wps = d["waypoints"]
    if not isinstance(wps, list) or not 1 <= len(wps) <= MAX_WAYPOINTS:
        raise MotionRefused(f"the motion's waypoints must be a list of 1 to {MAX_WAYPOINTS} poses")
    for i, w in enumerate(wps):
        if not isinstance(w, list) or len(w) != len(joints) or not all(_number(x) for x in w):
            raise MotionRefused(f"waypoint {i} must be {len(joints)} finite numbers, one per joint")
    note = d.get("note")
    if note is not None:
        if not isinstance(note, str) or len(note) > MAX_NOTE:
            raise MotionRefused(f"the motion's note must be text of at most {MAX_NOTE} characters")
        _, bad = one_line(note)
        if bad is not None:
            raise MotionRefused(f"the motion's note has a character that is not printable at {bad}: "
                                f"{shown(note)}")
    return {"format": FORMAT, "version": VERSION, "station": d["station"], "arm": d["arm"], "joints": list(joints),
            "units": "rad", "speed": float(d["speed"]), "waypoints": [[float(x) for x in w] for w in wps],
            "note": note}


def parse_source(data: bytes) -> dict[str, Any]:
    """The motion an agent wrote, from its exact bytes, in its normal form (``check_motion``)."""
    return check_motion(_strict_json(data, "the motion"))


def artifact_bytes(doc: Mapping[str, Any]) -> bytes:
    """The artifact's bytes: one canonical form (sorted keys, two space indent, ASCII, a final newline)."""
    return (json.dumps(doc, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def parse_artifact(data: bytes) -> dict[str, Any]:
    """An artifact from its exact bytes, every field checked, or ``MotionRefused``. Its motion is checked as a
    source is. Bytes that are not in the one canonical form are refused too: an artifact has exactly one spelling."""
    doc = _keys(_strict_json(data, "the artifact"), ARTIFACT_KEYS, ARTIFACT_KEYS, "the artifact")
    if doc["format"] != ARTIFACT_FORMAT or doc["version"] != VERSION or isinstance(doc["version"], bool):
        raise MotionRefused(f"the artifact is not a {ARTIFACT_FORMAT} version {VERSION}")
    for k in ("workspace_id", "station", "station_id"):
        if not isinstance(doc[k], str) or not doc[k]:
            raise MotionRefused(f"the artifact's {k} is blank")
    motion = check_motion(doc["motion"])
    if motion != doc["motion"]:
        raise MotionRefused("the artifact's motion is not in its normal form")
    if motion["station"] != doc["station"]:
        raise MotionRefused(f"the artifact is bound to station {doc['station']!r} but its motion says "
                            f"{motion['station']!r}")
    b = doc["binding"]
    if not isinstance(b, dict) or set(b) != {"snapshot_id", "calibrations", "calibration_digest"}:
        raise MotionRefused("the artifact's binding is not {snapshot_id, calibrations, calibration_digest}")
    cals = b["calibrations"]
    if (not isinstance(cals, dict) or not cals or not all(isinstance(r, str) and r for r in cals)
            or not all(isinstance(v, str) and _SHA.match(v) for v in cals.values())):
        raise MotionRefused("the artifact's calibrations are not one sha256 per role")
    if b["calibration_digest"] != digest_of(cals) or not isinstance(b["snapshot_id"], str):
        raise MotionRefused("the artifact's calibration digest does not match its calibrations")
    if motion["arm"] not in cals:
        raise MotionRefused(f"the artifact binds no calibration for its arm {motion['arm']!r}")
    a = doc["author"]
    if not isinstance(a, dict) or set(a) != {"kind", "key_id", "level"} or a["kind"] != "agent" \
            or not isinstance(a["key_id"], str) or not a["key_id"]:
        raise MotionRefused("the artifact's author is not an agent key")
    if isinstance(doc["submitted_at_ns"], bool) or not isinstance(doc["submitted_at_ns"], int) \
            or doc["submitted_at_ns"] <= 0:
        raise MotionRefused("the artifact's submit time is not a time")
    if not isinstance(doc["source_sha256"], str) or not _SHA.match(doc["source_sha256"]):
        raise MotionRefused("the artifact's source sha256 is not a sha256")
    if artifact_bytes(doc) != bytes(data):
        raise MotionRefused("the artifact's bytes are not its one canonical form")
    return doc


def blob_key(workspace_id: str, sha: str) -> str:
    return f"{BLOB_PREFIX}/{workspace_id}/{sha}.json"


def check_sha(sha: Any) -> str:
    if not isinstance(sha, str) or not _SHA.match(sha):
        raise MotionRefused(f"{flat(sha)!r} is not an artifact id: an artifact is named by its sha256 (64 hex digits)")
    return sha


def submitted_id(workspace_id: str, sha: str) -> str:
    from rplat.schema import derived_id

    return derived_id("ev", EV_SUBMITTED, workspace_id, sha)


# ---------------------------------------------------------------- the station and its binding


def find_station(meta: Any, workspace_id: str, name: str) -> Any:
    """The station named ``name`` in this workspace, never made here: unknown or ambiguous is refused."""
    from rplat.schema import Station

    found = [s for s in meta.find(Station, name=name) if s.workspace_id == workspace_id]
    if not found:
        raise MotionRefused(f"unknown station {flat(name)!r} in workspace {workspace_id}: enrol it first")
    if len(found) > 1:
        raise MotionRefused(f"{len(found)} stations are named {flat(name)!r} in workspace {workspace_id}: ambiguous")
    return found[0]


def current(meta: Any, station: Any) -> Any:
    from rplat.station.snapshot import current_snapshot

    snap = current_snapshot(meta, station)
    if snap is None:
        raise MotionRefused(f"station {station.name} has no snapshot, so no calibration to bind to: enrol it first")
    return snap


def binding_of(snap: Any, arm: str) -> dict[str, Any]:
    """The station's calibration now: its snapshot and every calibration digest in it. Refused when the arm has
    none (a missing calibration never binds)."""
    cals = {c.role: c.digest for c in snap.calibrations}
    if not cals or arm not in cals:
        raise MotionRefused(f"station snapshot {snap.id} holds no calibration for arm {flat(arm)!r}: nothing to bind "
                            "the motion to")
    bad = [r for r, d in cals.items() if not isinstance(d, str) or not _SHA.match(d)]
    if bad:
        raise MotionRefused(f"station snapshot {snap.id}: the calibration of {bad} has no sha256")
    return {"snapshot_id": snap.id, "calibrations": dict(sorted(cals.items())), "calibration_digest": digest_of(cals)}


def arm_device(snap: Any, arm: str) -> Any:
    found = [d for d in snap.devices if d.role == arm and d.kind == "arm"]
    if len(found) != 1:
        raise MotionRefused(f"station snapshot {snap.id} has no arm {flat(arm)!r}")
    return found[0]


def station_is_simulated(snap: Any) -> bool:
    """Whether every arm of the snapshot is a simulated (fake) adapter, asked of the adapter class. An adapter this
    build does not know reads as real: the stricter rule."""
    from rplat import slots
    from rplat.slots.base import is_fake

    arms = [d for d in snap.devices if d.kind == "arm"]
    known = slots.adapters("robot")
    return bool(arms) and all(d.adapter in known and is_fake(known[d.adapter]) for d in arms)


def calibration_problems(platform: Any, workspace_id: str, station_name: str, doc: Mapping[str, Any]) -> list[str]:
    """Why ``doc``'s binding does not hold on station ``station_name`` now, or []: the station must be the one it
    names (by name and id), its current snapshot's calibrations must be the bound ones, and so must the device's own
    calibration (read now)."""
    from rplat.station import calibration as cal
    from rplat.station.folder import station_folder

    meta = platform.meta
    if doc["station"] != station_name:
        return [f"the artifact is for station {doc['station']!r}, not {flat(station_name)!r}"]
    try:
        station = find_station(meta, workspace_id, station_name)
        if station.id != doc["station_id"]:
            return [f"the artifact is bound to station id {doc['station_id']}, station {station_name} is {station.id}"]
        snap = current(meta, station)
        now = binding_of(snap, doc["motion"]["arm"])
    except MotionRefused as e:
        return [str(e)]
    bound = doc["binding"]
    out = []
    if now["calibration_digest"] != bound["calibration_digest"]:
        roles = sorted(r for r in set(now["calibrations"]) | set(bound["calibrations"])
                       if now["calibrations"].get(r) != bound["calibrations"].get(r))
        out.append(f"the station's calibration changed since the motion was bound (roles {roles}, snapshot "
                   f"{bound['snapshot_id']} then, {snap.id} now): the binding is void; submit the motion again to "
                   "bind it to the calibration now, and have a person review the new artifact")
    device = cal.SimCalibrationDevice(station_folder(platform, workspace_id, station.id) / "device")
    for role, digest in sorted(bound["calibrations"].items()):
        try:
            live = cal.values_digest(device.read_calibration(role))
        except Exception as e:  # noqa: BLE001 (a calibration that cannot be read never matches: refused, named)
            out.append(f"the device's calibration of {role} cannot be read: {type(e).__name__}")
            continue
        if live != digest:
            out.append(f"the device's calibration of {role} is not the bound one: the binding is void until the "
                       "calibration is restored or the motion is bound again and reviewed")
    return out


def arm_limits(profile: Mapping[str, Any], arm: str, joints: Sequence[str]) -> tuple[Any, tuple[float, ...]]:
    """``(SafetyLimits, start pose)`` for this arm's joints, from a snapshot's safety profile, every value checked
    by ``SafetyLimits``; refused when the profile is missing, malformed or names other joints."""
    from rplat.safety import SafetyLimits
    from rplat.station.limits import PROFILE_KEYS, ProfileError, start_pose_of

    if not isinstance(profile, Mapping) or not profile:
        raise MotionRefused("the station snapshot has no safety profile: no limits to dry-run against")
    keys = set(profile)
    if keys != set(PROFILE_KEYS):
        raise MotionRefused(f"the station's safety profile: missing {sorted(PROFILE_KEYS - keys)}, unknown "
                            f"{sorted(keys - PROFILE_KEYS)}")
    try:
        ws = profile["workspace"]
        lim = SafetyLimits(joint_order=tuple(profile["joint_order"]), lo=tuple(profile["lo"]),
                           hi=tuple(profile["hi"]), max_step=tuple(profile["max_step"]),
                           max_speed=tuple(profile["max_speed"]), watchdog_s=profile["watchdog_s"],
                           workspace=None if ws is None else (tuple(ws[0]), tuple(ws[1])),
                           max_force=profile["max_force"],
                           safe_pose=None if profile["safe_pose"] is None else tuple(profile["safe_pose"]),
                           safe_pose_tol=profile["safe_pose_tol"])
        start, _ = start_pose_of(profile)
    except (TypeError, ValueError, KeyError, ProfileError) as e:
        raise MotionRefused(f"the station's safety profile makes no limits: {e}") from None
    names = [f"{arm}/{j}" for j in joints]
    missing = [n for n in names if n not in lim.joint_order]
    if missing:
        raise MotionRefused(f"the station's safety profile has no limits for {missing}")
    return lim, tuple(start[lim.joint_order.index(n)] for n in names)


def virtual_arm(snap: Any, motion: Mapping[str, Any], episode_s: float) -> Any:
    from rplat.agent.cell import STEPS_PER_CALL
    from rplat.agent.dryrun import VirtualArm

    lim, start = arm_limits(snap.safety_profile, motion["arm"], motion["joints"])
    idx = [lim.joint_order.index(f"{motion['arm']}/{j}") for j in motion["joints"]]
    rate = float(snap.control_hz)
    if not (math.isfinite(rate) and rate > 0) or not (math.isfinite(episode_s) and episode_s > 0):
        raise MotionRefused("the station's control rate and the episode length must be numbers > 0")
    try:
        return VirtualArm(names=tuple(f"{motion['arm']}/{j}" for j in motion["joints"]),
                          lo=tuple(float(lim.lo[i]) for i in idx), hi=tuple(float(lim.hi[i]) for i in idx),
                          max_step=tuple(float(lim.max_step[i]) for i in idx),
                          max_speed=tuple(float(lim.max_speed[i]) for i in idx),
                          start=tuple(float(x) for x in start), dt=1.0 / rate, steps_per_call=STEPS_PER_CALL,
                          max_rows=max(1, int(episode_s * rate)),
                          tick_ns=round(1e9 / rate))  # the loop's period (``LoopSettings.period_ns``)
    except ValueError as e:
        raise MotionRefused(f"the station's limits make no arm to dry-run against: {e}") from None


def waypoint_problems(motion: Mapping[str, Any], arm: Any) -> list[str]:
    """Waypoints outside the station's joint limits (a dry run would find them too; this names them all)."""
    out = []
    for i, w in enumerate(motion["waypoints"]):
        for j, x in enumerate(w):
            if not arm.lo[j] <= x <= arm.hi[j]:
                out.append(f"waypoint {i}: {arm.names[j]} at {x:.4f} is outside the station's limits "
                           f"[{arm.lo[j]:.4f}, {arm.hi[j]:.4f}]")
    return out


class MotionSkills:
    """The one skill an artifact runs as, ``agent_motion``: the motion's waypoints followed at its speed by the
    scripted policy's path follower (``policy:scripted``), one chunk of ``HORIZON`` rows per step. Done, ``ok``, only
    once the follower has covered the whole path (its progress at the path's full length, measured from the pose the
    first step read, less ``TOL``) and the arm reads within ``TOL`` of the last waypoint: a path that ends where it
    began is run, not skipped. Out of ``max_steps`` first, it is done and not ok. Built per run, never registered; it
    only proposes chunks, and the station runs them through System 0."""

    TOL = 0.02

    def __init__(self, motion: Mapping[str, Any], rate_hz: float, sha: str | None = None, max_steps: int = 100_000,
                 on_step: Any = None):
        from rplat.agent.cell import HORIZON

        #: called at the start of every step, before the chunk is planned (a run's ``RunChecks.step``)
        self.on_step = on_step
        self.motion = dict(motion)
        self.arm, self.joints = motion["arm"], tuple(motion["joints"])
        self.dt, self.horizon, self.max_steps = 1.0 / float(rate_hz), HORIZON, max_steps
        self.waypoints = tuple(tuple(float(x) for x in w) for w in motion["waypoints"])
        self.speed = float(motion["speed"])
        self.description = f"agent motion {sha[:12]}" if sha else "agent motion"
        self._run: dict[str, Any] | None = None

    def skills(self) -> tuple[Any, ...]:
        from rplat.slots import SkillSpec

        return (SkillSpec(MOTION_SKILL, self.description),)

    def _known(self, skill: str) -> None:
        if skill != MOTION_SKILL:
            raise KeyError(f"no skill {skill!r}")

    def observation_spec(self, skill: str) -> tuple[Any, ...]:
        from rplat.schema import ObservationPart

        self._known(skill)
        return (ObservationPart(key=f"{self.arm}/joint_states", kind="joint_state", role=self.arm,
                                shape=(len(self.joints),)),)

    def action_spec(self, skill: str) -> Any:
        from rplat.schema import ActionPart, ActionSpec

        self._known(skill)
        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute", units="rad",
                                            components=self.joints)])

    def start(self, skill: str, args: Mapping[str, Any]) -> None:
        from rplat import slots

        self._known(skill)
        if not isinstance(args, Mapping) or args:
            raise ValueError(f"skill {skill!r} takes no args")
        follower = slots.create("policy", "scripted", arm=self.arm, joints=self.joints, waypoints=self.waypoints,
                                speed=self.speed, tol=self.TOL, horizon=self.horizon, dt=self.dt, units="rad")
        follower.load(None)
        follower.reset()
        self._run = {"follower": follower, "total": None, "steps": 0}

    def step(self, inp: Any) -> Any:
        import numpy as np

        from rplat.slots import SkillStep, check_input

        if self._run is None:
            raise RuntimeError("no skill is running")
        if self.on_step is not None:
            self.on_step()
        check_input(self.observation_spec(MOTION_SKILL), inp)
        q = np.asarray(inp.observations[f"{self.arm}/joint_states"], dtype=float)
        run = self._run
        if run["total"] is None:  # the path's length, from where the arm is as it starts (the follower's own rule)
            pts = [q, *(np.asarray(w, dtype=float) for w in self.waypoints)]
            run["total"] = float(sum(np.max(np.abs(b - a)) for a, b in zip(pts, pts[1:])))
        covered = run["follower"].progress >= run["total"] - self.TOL  # an arm settles a little short of a pose
        if covered and float(np.max(np.abs(q - np.asarray(self.waypoints[-1])))) <= self.TOL:
            self._run = None
            return SkillStep(chunk=None, done=True, ok=True)
        if run["steps"] >= self.max_steps:
            self._run = None
            return SkillStep(chunk=None, done=True, ok=False)
        run["steps"] += 1
        return SkillStep(chunk=run["follower"].infer(inp), done=False)


PLAN = ({"skill": MOTION_SKILL, "args": {}},)


def dry_run_motion(platform: Any, motion: Mapping[str, Any], snap: Any, episode_s: float,
                   sha: str | None = None) -> Any:
    """Dry-run the motion with the driver a run would use, against the station's limits in ``snap``."""
    from rplat.agent.cell import HORIZON, PlanDriver
    from rplat.agent.dryrun import dry_run, warm_up

    arm = virtual_arm(snap, motion, episode_s)
    rate = float(snap.control_hz)

    def make_driver() -> Any:
        return PlanDriver(MotionSkills(motion, rate, sha), [dict(s) for s in PLAN], horizon=HORIZON, dt=1.0 / rate)

    warm_up(make_driver, arm)  # the platform's own driver: load what it loads before the wires go up
    return dry_run(make_driver, arm, scratch=platform.workdir("agent", "motion", "dry_runs"))


# ---------------------------------------------------------------- records


def record_refusal(platform: Any, workspace_id: str, stage: str, reason: str, *, sha: str | None = None,
                   station_id: str | None = None, extra: Mapping[str, Any] | None = None) -> str:
    """Write an ``agent_motion_refused`` event; returns the reason, with a note if the record failed."""
    from rplat.schema import Event

    try:
        platform.meta.put(Event(workspace_id=workspace_id, station_id=station_id, type=EV_REFUSED, severity="warn",
                                data={"stage": stage, "sha256": sha, "reason": reason, **dict(extra or {})}))
    except Exception as e:  # noqa: BLE001 (the refusal stands; say that its record did not land)
        return f"{reason} (the refusal could not be recorded: {type(e).__name__})"
    return reason


def _refuse(platform: Any, workspace_id: str, stage: str, e: MotionRefused, **kw: Any) -> MotionRefused:
    out = MotionRefused(record_refusal(platform, workspace_id, stage, str(e), **kw), dry_run=e.dry_run)
    return out


def _events(meta: Any, workspace_id: str, type_: str, sha: str) -> list[Any]:
    from rplat.schema import Event

    return sorted((e for e in meta.find(Event, type=type_)
                   if e.workspace_id == workspace_id and isinstance(e.data, Mapping) and e.data.get("sha256") == sha),
                  key=lambda e: (e.created_at, e.id))


@dataclass(frozen=True)
class Loaded:
    """An artifact read once from the blob store and verified: its exact bytes, its parsed document, its submit
    record."""

    sha: str
    data: bytes
    doc: dict[str, Any]
    submitted: Any


def load(platform: Any, workspace_id: str, sha: Any) -> Loaded:
    """Read the artifact ``sha`` once, hash those bytes, and parse them, or ``MotionRefused``: no submit record, a
    record for other bytes, a missing blob, or bytes that do not hash to ``sha`` (changed after submit) all refuse."""
    from rplat.schema import Event

    sha = check_sha(sha)
    sub = platform.meta.try_get(Event, submitted_id(workspace_id, sha))
    if sub is None or sub.type != EV_SUBMITTED or sub.workspace_id != workspace_id:
        raise MotionRefused(f"no agent motion {sha[:12]} was submitted in workspace {workspace_id}")
    if not isinstance(sub.data, Mapping) or sub.data.get("sha256") != sha \
            or sub.data.get("blob_key") != blob_key(workspace_id, sha):
        raise MotionRefused(f"the submit record of {sha[:12]} names other bytes")
    try:
        data = platform.blob.get(blob_key(workspace_id, sha))
    except (KeyError, FileNotFoundError):
        raise MotionRefused(f"agent motion {sha[:12]}: its artifact is missing from the blob store") from None
    got = sha256_hex(data)
    if got != sha:
        raise MotionRefused(f"agent motion {sha[:12]}: the stored bytes hash to {got[:12]}, not {sha[:12]}; they "
                            "changed after it was submitted, so no review covers them")
    doc = parse_artifact(data)
    if doc["workspace_id"] != workspace_id:
        raise MotionRefused(f"agent motion {sha[:12]} is for workspace {doc['workspace_id']}, not {workspace_id}")
    if sub.station_id != doc["station_id"]:
        raise MotionRefused(f"the submit record of {sha[:12]} names another station than the artifact")
    return Loaded(sha, bytes(data), doc, sub)


def reviewer_problems(meta: Any, workspace_id: str, member_id: Any, *, doc: Mapping[str, Any],
                      simulated: bool) -> list[str]:
    """Why ``member_id`` cannot review ``doc``, or []. A live person member of the workspace whose roles may start
    motion there; never an agent, never the author's key."""
    from rplat.api.auth import Access, NotFound, WorkspaceNotFound

    if not isinstance(member_id, str) or not member_id.strip():
        return ["no member is named: a person reviews agent motion"]
    try:
        p = Access(meta, None, cache_s=0).member_access(workspace_id, member_id)
    except WorkspaceNotFound:
        return [f"workspace {workspace_id} has no member record: nobody there can review"]
    except NotFound:
        return [f"{flat(member_id)} is not a live member of workspace {workspace_id}"]
    if p.kind != "person":
        return [f"member {member_id} is an agent: a person reviews agent motion, never an agent"]
    key_id = doc["author"]["key_id"]
    if isinstance(p.subject, str) and key_id in p.subject.split(":"):
        return [f"member {member_id} holds the author's key {key_id}: an author never reviews its own motion"]
    starts_here = p.can("session:start") and doc["station_id"] in p.start_stations
    if simulated:
        if not (starts_here or any(p.can(x) for x in REVIEW_SIM_PERMISSIONS)):
            return [f"member {member_id} holds {list(p.roles) or 'no role'}; reviewing motion for a simulated "
                    f"station needs session:start on station {doc['station_id']}, or "
                    f"{' or '.join(REVIEW_SIM_PERMISSIONS)}"]
    elif not starts_here:
        return [f"member {member_id} may not start sessions on station {doc['station_id']}: reviewing motion for a "
                "real station needs session:start there"]
    return []


def _simulated(meta: Any, doc: Mapping[str, Any]) -> bool:
    from rplat.schema import StationSnapshot

    snap = meta.try_get(StationSnapshot, doc["binding"]["snapshot_id"])
    return snap is not None and snap.station_id == doc["station_id"] and station_is_simulated(snap)


def review_state(platform: Any, workspace_id: str, loaded: Loaded) -> dict[str, Any]:
    """Who approved and who rejected exactly these bytes, each approver checked again now. ``ok`` when at least one
    approver still qualifies and nobody rejected them."""
    meta = platform.meta
    simulated = _simulated(meta, loaded.doc)
    approved, rejected, void = [], [], []
    for e in _events(meta, workspace_id, EV_REVIEWED, loaded.sha):
        d = e.data
        who, decision = d.get("member_id"), d.get("decision")
        if decision == "rejected":
            rejected.append(who)
            continue
        if decision != "approved":
            void.append(f"review {e.id} records the decision {flat(decision)!r}")
            continue
        why = reviewer_problems(meta, workspace_id, who, doc=loaded.doc, simulated=simulated)
        (void.append(f"review by {flat(who)} no longer counts: {why[0]}") if why else approved.append(who))
    approved = list(dict.fromkeys(approved))
    return {"approved": approved, "rejected": list(dict.fromkeys(rejected)), "void": void,
            "ok": bool(approved) and not rejected}


# ---------------------------------------------------------------- submit, review, show, run


def submit(platform: Any, wiring: Any, source: bytes, *, key: Any, workspace_id: str, allow_fakes: bool = False,
           episode_s: float | None = None, now_ns: int | None = None) -> dict[str, Any]:
    """Store an agent's motion as an artifact bound to ``wiring``'s station and its calibration now, after a dry
    run passes. Needs the agent's cell key for this station at ``SUBMIT_LEVEL`` or above. Everything is checked
    before anything is stored; on a refusal nothing is stored and the refusal is recorded."""
    from rplat.agent.cell import DEFAULT_EPISODE_S
    from rplat.agent.permissions import KeyStore, rank
    from rplat.schema import Event

    episode_s = DEFAULT_EPISODE_S if episode_s is None else float(episode_s)
    source_sha = sha256_hex(source) if isinstance(source, (bytes, bytearray)) else None
    station_id = None
    try:
        try:
            grant = KeyStore(platform.home).check(key)
        except Refused as e:
            raise MotionRefused(f"a motion is submitted with the agent's cell key: {e}") from None
        if rank(grant.level) < rank(SUBMIT_LEVEL):
            raise MotionRefused(f"agent key {grant.key_id} is {grant.level}; submitting motion needs {SUBMIT_LEVEL}")
        if grant.workspace_id != workspace_id or grant.station != wiring.station:
            raise MotionRefused(f"agent key {grant.key_id} is for station {grant.station} in {grant.workspace_id}, "
                                f"not {wiring.station} in {workspace_id}")
        motion = parse_source(source)
        if motion["station"] != wiring.station:
            raise MotionRefused(f"the motion is for station {shown(motion['station'], 70)}, the station here is "
                                f"{wiring.station!r}")
        if motion["arm"] != wiring.role:
            raise MotionRefused(f"the motion drives arm {shown(motion['arm'], 70)}; station {wiring.station}'s arm "
                                f"is {wiring.role!r}")
        station = find_station(platform.meta, workspace_id, wiring.station)
        station_id = station.id
        snap = current(platform.meta, station)
        dev = arm_device(snap, motion["arm"])
        if tuple(motion["joints"]) != tuple(dev.joint_names):
            raise MotionRefused(f"the motion names joints {[shown(j, 30) for j in motion['joints']]}; arm "
                                f"{motion['arm']} has {list(dev.joint_names)}, in that order")
        binding = binding_of(snap, motion["arm"])
        arm = virtual_arm(snap, motion, episode_s)
        bad = waypoint_problems(motion, arm)
        if bad:
            raise MotionRefused("the motion leaves the station's limits: " + "; ".join(bad[:5])
                                + (f"; and {len(bad) - 5} more" if len(bad) > 5 else ""))
        dr = dry_run_motion(platform, motion, snap, episode_s)
        if not dr.ok:
            raise MotionRefused(f"the dry run failed: {dr.reason}", dry_run=dr)
        doc = {"format": ARTIFACT_FORMAT, "version": VERSION, "workspace_id": workspace_id,
               "station": wiring.station, "station_id": station.id, "binding": binding,
               "author": {"kind": "agent", "key_id": grant.key_id, "level": grant.level},
               "submitted_at_ns": int(time.time_ns() if now_ns is None else now_ns), "source_sha256": source_sha,
               "motion": motion}
        data = artifact_bytes(doc)
        if len(data) > MAX_BYTES:
            raise MotionRefused(f"the artifact would be {len(data)} bytes, more than {MAX_BYTES}")
        parse_artifact(data)  # the bytes stored read back as the artifact meant
    except MotionRefused as e:
        raise _refuse(platform, workspace_id, "submit", e, station_id=station_id,
                      extra={"source_sha256": source_sha,
                             "dry_run": e.dry_run.to_dict() if e.dry_run is not None else None}) from None
    sha = sha256_hex(data)
    key_ = blob_key(workspace_id, sha)
    blob = platform.blob
    if blob.exists(key_):
        if sha256_hex(blob.get(key_)) != sha:
            raise _refuse(platform, workspace_id, "submit", MotionRefused(
                f"blob {key_} holds other bytes than its name says: refusing to overwrite"), sha=sha,
                station_id=station.id)
    else:
        blob.put(key_, data)
        if sha256_hex(blob.get(key_)) != sha:
            raise _refuse(platform, workspace_id, "submit", MotionRefused(
                f"blob {key_} does not read back as written"), sha=sha, station_id=station.id)
    ev = Event(id=submitted_id(workspace_id, sha), workspace_id=workspace_id, station_id=station.id,
               type=EV_SUBMITTED, data={"sha256": sha, "blob_key": key_, "station": wiring.station,
                                        "binding": binding, "author_key_id": grant.key_id,
                                        "source_sha256": source_sha, "dry_run": dr.to_dict()})
    if platform.meta.try_get(Event, ev.id) is None:  # the same bytes submitted again: one record, already there
        platform.meta.put(ev)  # visible from here: the bytes are already in place
    return {"sha256": sha, "blob_key": key_, "station": wiring.station, "station_id": station.id,
            "binding": binding, "dry_run": dr.to_dict(), "artifact": doc}


def show(platform: Any, sha: Any, *, workspace_id: str) -> dict[str, Any]:
    """The artifact as its verified bytes say, with its reviews (each approver checked again now)."""
    loaded = load(platform, workspace_id, sha)
    return {"sha256": loaded.sha, "artifact": loaded.doc, "bytes": len(loaded.data),
            "dry_run": loaded.submitted.data.get("dry_run"), "reviews": review_state(platform, workspace_id, loaded)}


def review(platform: Any, sha: Any, *, member_id: Any, workspace_id: str, approve: bool,
           env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """A person's decision on exactly the bytes ``sha`` names, recorded as ``agent_motion_reviewed``. ``member_id``
    is who the system says is acting (the signed-in member, or a plain local home's local owner), never a name the
    caller typed. Refused, recorded: a shell holding an agent key, no member, an agent member, a member whose roles
    may not start motion there, and bytes that are not the submitted ones."""
    from rplat.schema import Event

    env = os.environ if env is None else env
    try:
        sha = check_sha(sha)
        if AGENT_KEY_ENV in env:
            raise MotionRefused(f"{AGENT_KEY_ENV} is set in this shell: a review is a person's, never the agent's; "
                                "review from a shell that holds no agent key")
        loaded = load(platform, workspace_id, sha)
        why = reviewer_problems(platform.meta, workspace_id, member_id, doc=loaded.doc,
                                simulated=_simulated(platform.meta, loaded.doc))
        if why:
            raise MotionRefused(why[0])
    except MotionRefused as e:
        raise _refuse(platform, workspace_id, "review", e, sha=sha if isinstance(sha, str) else None,
                      extra={"member_id": member_id if isinstance(member_id, str) else None}) from None
    decision = "approved" if approve else "rejected"
    platform.meta.put(Event(workspace_id=workspace_id, station_id=loaded.doc["station_id"], type=EV_REVIEWED,
                            data={"sha256": sha, "decision": decision, "member_id": member_id,
                                  "station": loaded.doc["station"]}))
    return {"sha256": sha, "decision": decision, "member_id": member_id,
            "reviews": review_state(platform, workspace_id, loaded)}


def approved_reviews(platform: Any, workspace_id: str, loaded: Loaded) -> dict[str, Any]:
    """``review_state`` of exactly these bytes when a qualifying person approved them and nobody rejected them, else
    ``MotionRefused``."""
    reviews = review_state(platform, workspace_id, loaded)
    if reviews["rejected"]:
        raise MotionRefused(f"agent motion {loaded.sha[:12]} was rejected by {reviews['rejected']}: it does not run")
    if not reviews["ok"]:
        extra = f" ({'; '.join(reviews['void'])})" if reviews["void"] else ""
        raise MotionRefused(f"agent motion {loaded.sha[:12]} is not reviewed: a person must review exactly these "
                            f"bytes before they run{extra}")
    return reviews


@dataclass
class MotionRun:
    sha: str
    run: Any  # rplat.agent.cell.PlanRun
    dry_run: Any
    approved: list[str]  # the approvals the final check accepted (after System 0 armed, before its first command)
    stopped_by_check: dict[str, Any] | None = None  # {stage, reason}: a check that stopped the motion

    @property
    def completed(self) -> bool:
        return bool(self.run.completed) and self.stopped_by_check is None

    @property
    def clamped_rows(self) -> int:
        """Rows of the motion System 0 changed before they went out (the episode's ``clamped`` flags)."""
        ep = self.run.episode
        return int((getattr(ep, "flags", None) or {}).get("clamped", 0)) if ep is not None else 0

    def to_dict(self) -> dict[str, Any]:
        return {"sha256": self.sha, "approved_by": list(self.approved), "dry_run": self.dry_run.to_dict(),
                **self.run.to_dict(), "stopped_by_check": self.stopped_by_check, "clamped_rows": self.clamped_rows}


class RunChecks:
    """A run's checks once it is past ``ready``: the reviews of exactly these bytes (an approval that still counts and
    no rejection), the binding (the station by name and id, the calibrations of its current snapshot and of the
    device, read now) and the station's enrolment (its current snapshot is the one the run's station check passed).

    - ``check()``: all of them, or ``MotionRefused`` naming every fault; returns the review state.
    - ``armed(snapshot)``: the final check, called by the loop once System 0 has armed and before the scene reset
      and the first command. Its review state is what the run record names.
    - ``step()``: at the motion's first policy call after arming, before its first chunk is planned.
    - ``tick(t_ns)``: on every tick of the open episode; checks every ``every`` ticks (``RECHECK_S`` of station
      time, 7 ticks at 30 Hz).

    After arming, a check that fails (or cannot run) stops the motion through the normal stop path: the station's
    stop latch is set with the reason, so System 0 refuses every write after it, the episode ends ``stop_latch`` and
    the session is sealed (ADR 0007); a person clears the latch. ``stopped`` is ``(stage, reason)`` of the first
    check that stopped it."""

    def __init__(self, platform: Any, workspace_id: str, station: str, loaded: Loaded, rate_hz: float,
                 snapshot_id: str):
        self.platform, self.workspace_id, self.station, self.loaded = platform, workspace_id, station, loaded
        self.every = max(1, int(RECHECK_S * float(rate_hz)))
        #: the snapshot ``ready`` dry-ran against (its limits): the run's station check must pass this very one, and
        #: it must stay the station's current snapshot
        self.snapshot_id = snapshot_id
        self.armed_ok = False  # the final check ran (System 0 armed)
        self.final: dict[str, Any] | None = None  # the review state the final check accepted
        self.stopped: tuple[str, str] | None = None
        self.checks = 0
        self._ticks = 0
        self._stepped = False

    def check(self) -> dict[str, Any]:
        self.checks += 1
        meta = self.platform.meta
        problems: list[str] = []
        try:
            reviews = approved_reviews(self.platform, self.workspace_id, self.loaded)
        except MotionRefused as e:
            reviews, problems = None, [str(e)]
        problems += calibration_problems(self.platform, self.workspace_id, self.station, self.loaded.doc)
        try:
            snap = current(meta, find_station(meta, self.workspace_id, self.station))
        except MotionRefused as e:
            problems.append(str(e))
        else:
            if snap.id != self.snapshot_id:
                problems.append(f"station {self.station} was enrolled again since the run's checks (snapshot "
                                f"{self.snapshot_id} dry-run against, {snap.id} now)")
        if problems:
            raise MotionRefused("; ".join(dict.fromkeys(problems)))
        assert reviews is not None
        return reviews

    def _stop_unless_ok(self, stage: str) -> dict[str, Any] | None:
        if self.stopped is not None:
            return None
        try:
            return self.check()
        except Exception as e:  # noqa: BLE001 (a check that cannot run stops the motion: fail closed, named)
            why = str(e) if isinstance(e, MotionRefused) else f"the check could not run: {type(e).__name__}: {e}"
            self.stop(stage, why)
            return None

    def stop(self, stage: str, reason: str) -> None:
        from rplat.safety import station_latch

        if self.stopped is None:
            self.stopped = (stage, reason)
        station_latch(self.loaded.doc["station_id"]).set(
            f"agent motion check ({stage}): {flat(reason)[:400]}", by="agent_motion")

    def armed(self, snapshot: Any) -> None:
        self.armed_ok = True
        checked = getattr(snapshot, "id", None)
        if checked != self.snapshot_id:
            self.stop("armed", f"the run's station check passed snapshot {flat(checked)}, not {self.snapshot_id}, "
                               f"the one the motion was dry-run against: station {self.station} was enrolled again")
            return
        self.final = self._stop_unless_ok("armed")

    def step(self) -> None:
        if not self.armed_ok or self._stepped:
            return  # before arming (the loop's warm-up call) the final check has not run; after the first, ticks do
        self._stepped = True
        self._stop_unless_ok("first_call")

    def tick(self, t_ns: int) -> None:
        self._ticks += 1
        if self._ticks % self.every == 0:
            self._stop_unless_ok("running")


def ready(platform: Any, wiring: Any, sha: Any, *, workspace_id: str, episode_s: float,
          allow_fakes: bool = False) -> tuple[Loaded, dict, Any, Any]:
    """Every check a run makes before anything moves: a simulated station, the bytes, the reviews of exactly them,
    the binding on this station now, the station's stop latch clear, and a fresh dry run against its limits now.
    ``(loaded, reviews, dry run, snapshot)`` or ``MotionRefused``."""
    from rplat import slots
    from rplat.agent.cell import STATIONS
    from rplat.station.discovery import require_allowed
    from rplat.station.loop import stop_problems

    if wiring.station not in STATIONS:
        raise MotionRefused(f"station {flat(wiring.station)!r} is not a simulated cell; agent motion runs only on "
                            f"{list(STATIONS)} (ADR 0005: agents never start real motion)")
    try:
        robot_cls = require_allowed("robot", wiring.robot, allow_fakes)
    except ValueError as e:
        raise MotionRefused(f"the station's robot cannot be used: {e}") from None
    if not slots.is_fake(robot_cls):
        raise MotionRefused(f"robot {wiring.robot!r} is real: agent motion never starts real motion here (ADR 0005)")
    loaded = load(platform, workspace_id, sha)
    reviews = approved_reviews(platform, workspace_id, loaded)
    why = calibration_problems(platform, workspace_id, wiring.station, loaded.doc)
    if why:
        raise MotionRefused("; ".join(why))
    if wiring.role != loaded.doc["motion"]["arm"]:
        raise MotionRefused(f"the motion drives arm {loaded.doc['motion']['arm']!r}, the station config's arm is "
                            f"{wiring.role!r}")
    station = find_station(platform.meta, workspace_id, wiring.station)
    latched = stop_problems([station.id])
    if latched:
        raise MotionRefused(latched[0])
    snap = current(platform.meta, station)
    dev = arm_device(snap, wiring.role)
    if dev.adapter != wiring.robot:
        raise MotionRefused(f"the station config's robot {flat(wiring.robot)!r} is not the arm station "
                            f"{wiring.station} is enrolled with ({flat(dev.adapter)!r}, snapshot {snap.id}): a run "
                            "drives only the enrolled arm")
    dr = dry_run_motion(platform, loaded.doc["motion"], snap, episode_s, loaded.sha)
    if not dr.ok:
        raise MotionRefused(f"the dry run failed: {dr.reason}", dry_run=dr)
    return loaded, reviews, dr, snap


def run_motion(platform: Any, wiring: Any, sha: Any, *, workspace_id: str, allow_fakes: bool = False,
               episode_s: float | None = None, seed: int = 0) -> MotionRun:
    """Run a reviewed artifact on ``wiring``'s station: every check of ``ready``, then the cell's plan path (station
    check, System 0, one recorded session, on sim time). ``RunChecks`` reads the reviews, the binding and the
    enrolment again before the session is made, as the final check once System 0 has armed (before its first
    command), at the first policy call and every ``RECHECK_S`` while the motion runs. Refusals are recorded and raised
    as ``MotionRefused``; nothing moved. A check that stops a running motion is in the run record
    (``stopped_by_check``)."""
    from rplat import stop_signals
    from rplat.agent.cell import DEFAULT_EPISODE_S, PlanRefused, ensure_planner_config, run_plan_session
    from rplat.data.index import Index
    from rplat.schema import Event
    from rplat.station import loop as L

    episode_s = DEFAULT_EPISODE_S if episode_s is None else float(episode_s)
    meta = platform.meta
    try:
        if threading.current_thread() is not threading.main_thread():
            stop_signals.off_this_thread()
            why = stop_signals.stop_path()
            if why is not None:
                raise MotionRefused(f"no stop path for a run off the main thread: {why}")
        loaded, reviews, dr, snap = ready(platform, wiring, sha, workspace_id=workspace_id, episode_s=episode_s,
                                          allow_fakes=allow_fakes)
    except MotionRefused as e:
        raise _refuse(platform, workspace_id, "run", e, sha=sha if isinstance(sha, str) else None,
                      extra={"station": getattr(wiring, "station", None),
                             "dry_run": e.dry_run.to_dict() if e.dry_run is not None else None}) from None
    doc = loaded.doc
    rate = float(snap.control_hz)
    checks = RunChecks(platform, workspace_id, wiring.station, loaded, rate, snap.id)

    def make_skills() -> Any:
        checks.check()  # before the session is made: refused here, nothing is made
        return MotionSkills(doc["motion"], rate, loaded.sha, on_step=checks.step)

    lock = Index(platform.home / "index").locked()
    task = L.ensure_task(meta, workspace_id, lock)
    pc = ensure_planner_config(meta, task, PLANNER_ADAPTER, {"artifact_sha256": loaded.sha,
                                                              "author_key_id": doc["author"]["key_id"]},
                               PLANNER_VERSION, Index(platform.home / "index").locked())
    try:
        run = run_plan_session(platform, wiring, plan=[dict(s) for s in PLAN], make_skills=make_skills,
                               planner_config=pc, task=task, workspace_id=workspace_id, seed=seed,
                               episode_s=episode_s, sim_time=True, allow_fakes=allow_fakes,
                               instruction=f"agent motion {loaded.sha[:12]}", on_armed=checks.armed,
                               tick_guard=checks.tick)
    except (MotionRefused, Refused, PlanRefused, L.StationBlocked, ValueError) as e:
        reason = str(e) if not isinstance(e, L.StationBlocked) else f"the station check did not pass: {L.with_notes(e)}"
        raise _refuse(platform, workspace_id, "run", MotionRefused(reason), sha=loaded.sha,
                      station_id=doc["station_id"]) from None
    stopped = None if checks.stopped is None else {"stage": checks.stopped[0], "reason": checks.stopped[1]}
    if stopped is not None and stopped["stage"] == "armed":  # the final check: no command went out
        raise _refuse(platform, workspace_id, "run", MotionRefused(
            f"{stopped['reason']} (checked once System 0 armed, before its first command; the station's stop latch "
            "is set and a person clears it)"), sha=loaded.sha, station_id=doc["station_id"],
            extra={"session_id": run.session.session_id, "check": "armed", "file_state": run.session.file_state})
    out = MotionRun(loaded.sha, run, dr, list((checks.final or {}).get("approved") or []), stopped)
    meta.put(Event(workspace_id=workspace_id, station_id=doc["station_id"], session_id=run.session.session_id,
                   episode_id=run.episode.episode_id if run.episode else None, type=EV_RUN, data=out.to_dict()))
    return out


def render_artifact(shown_: Mapping[str, Any]) -> str:
    """What a reviewer reads: every value the platform wrote flat, the agent's note quoted through ``shown``."""
    doc = shown_["artifact"]
    m, b, rv = doc["motion"], doc["binding"], shown_["reviews"]
    lines = [f"agent motion {shown_['sha256']}",
             f"  station {flat(doc['station'])} ({flat(doc['station_id'])})  arm {flat(m['arm'])}  "
             f"joints {flat(', '.join(m['joints']))}",
             f"  bound to snapshot {flat(b['snapshot_id'])}, calibration {b['calibration_digest'][:16]}",
             f"  author: agent key {flat(doc['author']['key_id'])} ({flat(doc['author']['level'])})",
             f"  speed {m['speed']:g} rad/s, {len(m['waypoints'])} waypoints:"]
    lines += [f"    {i}: [{', '.join(f'{x:.4f}' for x in w)}]" for i, w in enumerate(m["waypoints"])]
    lines.append(f"  note: {shown(m['note']) if m.get('note') is not None else '(none)'}")
    from rplat.agent.dryrun import warning

    dr = shown_.get("dry_run") or {}
    lines.append(f"  dry run at submit: {'passed' if dr.get('ok') else 'not passed'}, {dr.get('rows')} steps, "
                 f"{dr.get('seconds')} s on an arm that tracks exactly")
    if warning(dr):
        lines.append(f"  {warning(dr)}")
    lines.append(f"  reviews: approved by {[flat(x) for x in rv['approved']] or 'nobody'}, rejected by "
                 f"{[flat(x) for x in rv['rejected']] or 'nobody'}" + (f"; {flat('; '.join(rv['void']))}"
                                                                         if rv["void"] else ""))
    return "\n".join(lines)
