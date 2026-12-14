"""Pipeline step: trim idle frames off the start and end of each episode."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import PipelineStep, StepOutput, register

DEFAULTS = {"idle_speed": 0.05, "pad_frames": 5, "lead_frames": 0, "trail_frames": 0, "min_frames": 2}


@register("pipeline_step", "trim_idle")
class TrimIdle(PipelineStep):
    """Cut the still start and the still end off each episode, keeping ``pad_frames`` either side of the motion.

    Still means every measured joint of every arm moves slower than ``idle_speed`` (rad/s) from one control step
    to the next. ``lead_frames`` and ``trail_frames`` cut that many more steps. The result is a derived episode
    with a narrower time window onto the same raw session: no data is copied. An episode with no motion, or fewer
    than ``min_frames`` steps left, is dropped. An episode flagged invalid is dropped.

    Params: ``sessions`` maps a session id to its raw file. An episode with no raw file is dropped, except one
    with no time window at all (nothing to read it by): that one is trimmed by count only, which is how the
    conformance suite runs this step on bare records."""

    CAPABILITIES = frozenset({"derives"})
    OPERATION = "trim_idle"
    VERSION = 1

    def example_params(self) -> Mapping[str, Any]:
        return {"lead_frames": 1, "trail_frames": 1}

    def run(self, episodes: Sequence[Any], params: Mapping[str, Any]) -> StepOutput:
        from rplat.data.derive import derived_episode, take
        from rplat.data.loader import FrameSource

        p = take(params, DEFAULTS)
        files = params.get("sessions", {})
        src = FrameSource(files)
        kept, dropped, derived = [], {}, []
        for ep in episodes:
            if "invalid" in ep.validity_flags:
                dropped[ep.id] = "flagged invalid"
                continue
            if ep.start_time_ns is None or ep.end_time_ns is None:
                if ep.session_id in files:
                    dropped[ep.id] = "no time window to trim"
                    continue
                n = ep.num_frames - p["lead_frames"] - p["trail_frames"]
                changes: dict[str, Any] = {"num_frames": max(n, 0)}
            else:
                if ep.session_id not in files:
                    dropped[ep.id] = f"no raw file given for session {ep.session_id}, so nothing to trim by"
                    continue
                try:
                    changes = self._window(src, ep, p)
                except (KeyError, OSError, ValueError) as e:
                    dropped[ep.id] = f"cannot read its raw data: {e}"
                    continue
                n = changes["num_frames"]
            if n < 1 or n < p["min_frames"]:
                dropped[ep.id] = ("no motion" if changes.get("idle") else
                                  f"{max(n, 0)} frames left after trimming, fewer than {p['min_frames']}")
                continue
            changes.pop("idle", None)
            kept.append(ep.id)
            derived.append(derived_episode(ep, self.OPERATION, self.VERSION, p, **changes))
        return StepOutput(kept=tuple(kept), dropped=dropped, derived=tuple(derived),
                          artifacts={"kept": len(kept), "dropped": len(dropped)})

    @staticmethod
    def _window(src: Any, ep: Any, p: Mapping[str, Any]) -> dict[str, Any]:
        import numpy as np

        starts, ends = [], []
        for role, (arm, lo, hi, _) in src.arrays(ep).items():
            if hi <= lo:
                continue
            t, st = arm.t[lo:hi], arm.state[lo:hi]
            dt = np.diff(t) / 1e9
            dq = np.abs(np.diff(st, axis=0))
            dq = np.nan_to_num(dq, nan=0.0)
            speed = np.zeros(len(t))
            if len(t) > 1:
                speed[1:] = dq.max(axis=1) / np.maximum(dt, 1e-9)
            moving = np.nonzero(speed >= p["idle_speed"])[0]
            if not len(moving):
                continue
            first = max(int(moving[0]) - p["pad_frames"], 0) + p["lead_frames"]
            last = min(int(moving[-1]) + p["pad_frames"], len(t) - 1) - p["trail_frames"]
            if last < first:
                continue
            starts.append(int(t[first]))
            ends.append(int(t[last]))
        if not starts:
            return {"num_frames": 0, "idle": True}
        a, b = min(starts), max(ends)
        n = max((arm.window(a, b)[1] - arm.window(a, b)[0]) for arm, _, _, _ in src.arrays(ep).values())
        return {"start_time_ns": a, "end_time_ns": b, "num_frames": n}
