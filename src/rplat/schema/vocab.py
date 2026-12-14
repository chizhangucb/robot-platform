"""Fixed word lists, checked in Python, never in a database or file format constraint.

Fields that use them are plain strings in storage and in the exported JSON schema, so adding a word is a code
change here and needs no migration. Code acts on these words (training filters, gates, permissions), so an
unknown word is refused rather than silently ignored.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import AfterValidator

# frames (ADR 0007)
CONTROL_SOURCES = frozenset({"policy", "human", "scripted_skill", "planner", "safety_override"})
TAKEOVER_PHASES = frozenset(
    {"autonomous", "takeover_start", "correcting", "handback", "pause", "sync", "blend", "rewind"}
)
NON_TRAINING_PHASES = frozenset({"pause", "sync", "blend", "rewind"})
FRAME_FLAGS = frozenset({"late", "stale", "clamped", "stop_latch"})

# episodes and sessions
VALIDITY_FLAGS = frozenset(
    {
        "invalid",  # failed a check, never trains or scores
        "test_only",  # recorded to test the platform, not real data
        "forced_handoff",  # control changed hands because something forced it
        "late_sample_dropped",  # a sample from inside the episode arrived after its commit (ADR 0007)
        "incomplete",  # no episode_commit in the file
        "recovered",  # read from a crashed, unsealed file by recover_unsealed
        "needs_review",  # ambiguous, a person decides
        "exception",  # a check was skipped, see CheckException
    }
)
SESSION_MODES = frozenset({"teleop", "autonomous", "dagger", "watch", "trial", "sim"})
EPISODE_SOURCES = frozenset({"real", "sim", "generated"})
END_REASONS = frozenset({"finished", "aborted", "stop_latch"})
OUTCOMES = frozenset({"success", "failure", "unknown"})
SPLIT_ROLES = frozenset({"train", "eval"})  # eval: scoring only, never trains

# actions (ADR 0008)
ACTION_SPACES = frozenset({"joint_position", "joint_velocity", "ee_pose", "gripper"})
ACTION_REFERENCES = frozenset({"absolute", "delta"})
ROTATION_WIDTHS = {"quat_wxyz": 4, "rot6d": 6, "axis_angle": 3}
ROTATION_FORMS = frozenset(ROTATION_WIDTHS)
COMMAND_SPACES = frozenset({"joint_position", "joint_velocity"})

# access
ROLES = frozenset({"operator", "engineer", "admin"})
MEMBER_KINDS = frozenset({"person", "agent"})

# places and hardware
DEVICE_KINDS = frozenset({"arm", "camera", "gripper", "sensor", "teleop", "line_io"})
STATION_STATUSES = frozenset({"setup", "improving", "operating", "paused"})
FIDELITY_LEVELS = frozenset({"L1", "L2", "L3"})

# measuring and improving
JUDGE_KINDS = frozenset({"ground_truth", "rule", "person", "model"})
COMPARISON_DECISIONS = frozenset({"candidate_better", "no_difference", "candidate_worse", "continue"})
ROUND_DECISIONS = frozenset({"continue", "climb", "stop", "pause"})
PROMOTION_ACTIONS = frozenset({"promote", "rollback"})
ROLLOUT_STATUSES = frozenset({"planned", "in_progress", "done", "rolled_back", "halted"})
JOB_STATUSES = frozenset({"queued", "running", "succeeded", "failed", "diverged", "cancelled"})
EXPERIMENT_STATUSES = frozenset({"proposed", "approved", "running", "done", "rejected", "blocked"})
SEVERITIES = frozenset({"info", "warn", "error", "critical"})
COST_KINDS = frozenset({"estimate", "actual"})


def one_of(what: str, words: frozenset[str]):
    """A plain ``str`` type that must be one of ``words``."""
    allowed = ", ".join(sorted(words))

    def check(v: str) -> str:
        if v not in words:
            raise ValueError(f"unknown {what} {v!r}, expected one of: {allowed}")
        return v

    return Annotated[str, AfterValidator(check)]


def all_of(what: str, words: frozenset[str]):
    """A tuple of strings that must each be one of ``words``. Order kept, duplicates removed."""
    allowed = ", ".join(sorted(words))

    def check(v: tuple[str, ...]) -> tuple[str, ...]:
        bad = [w for w in v if w not in words]
        if bad:
            raise ValueError(f"unknown {what} {bad[0]!r}, expected any of: {allowed}")
        return tuple(dict.fromkeys(v))

    return Annotated[tuple[str, ...], AfterValidator(check)]


ControlSource = one_of("control source", CONTROL_SOURCES)
TakeoverPhase = one_of("takeover phase", TAKEOVER_PHASES)
FrameFlags = all_of("frame flag", FRAME_FLAGS)
ValidityFlags = all_of("validity flag", VALIDITY_FLAGS)
SessionMode = one_of("session mode", SESSION_MODES)
EpisodeSource = one_of("episode source", EPISODE_SOURCES)
EndReason = one_of("end reason", END_REASONS)
Outcome = one_of("outcome", OUTCOMES)
SplitRole = one_of("split role", SPLIT_ROLES)
ActionSpace = one_of("action space", ACTION_SPACES)
ActionReference = one_of("action reference", ACTION_REFERENCES)
RotationForm = one_of("rotation form", ROTATION_FORMS)
CommandSpace = one_of("command space", COMMAND_SPACES)
RoleName = one_of("role", ROLES)
MemberKind = one_of("member kind", MEMBER_KINDS)
DeviceKind = one_of("device kind", DEVICE_KINDS)
StationStatus = one_of("station status", STATION_STATUSES)
FidelityLevel = one_of("fidelity level", FIDELITY_LEVELS)
JudgeKind = one_of("judge kind", JUDGE_KINDS)
ComparisonDecision = one_of("comparison decision", COMPARISON_DECISIONS)
RoundDecision = one_of("round decision", ROUND_DECISIONS)
PromotionAction = one_of("promotion action", PROMOTION_ACTIONS)
RolloutStatus = one_of("rollout status", ROLLOUT_STATUSES)
JobStatus = one_of("job status", JOB_STATUSES)
ExperimentStatus = one_of("experiment status", EXPERIMENT_STATUSES)
Severity = one_of("severity", SEVERITIES)
CostKind = one_of("cost kind", COST_KINDS)
