"""Latency of a checkpoint on the host that will run it, measured before it may run there.

``benchmark`` times ``Policy.infer`` (the whole call, input check and chunk included) on this machine and
``record`` stores the result in the checkpoint's ``metrics`` (ADR 0010 leaves the keys to A10), under keys that
name the host and the artifact's sha256::

    latency/<host id>/<artifact sha256>/p99_ms   (also p50_ms, max_ms, calls, load1, measured_at)

so a result measured on another host, or for another artifact, is simply not found. ``latency_problem`` is the
check the control loop runs at start (``rplat.improve.checkpoint.start_problems``): no result for this host and
this artifact, too few calls, or a p99 above half the control period, and the checkpoint does not run.

The host id is a hash of what makes timings comparable: the machine's name, OS and release, CPU architecture,
Python and numpy versions. Change any of them and the checkpoint is measured again.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

MIN_CALLS = 200  # fewer calls cannot place a p99
BUDGET_FRACTION = 0.5  # inference p99 must fit in half the control period
FIELDS = ("p50_ms", "p99_ms", "max_ms", "calls", "load1", "measured_at")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class LatencyRefused(ValueError):
    """No usable latency result for this host and artifact, or one over budget."""


def host_facts() -> dict[str, str]:
    import numpy as np

    u = platform.uname()
    return {"node": u.node, "system": u.system, "release": u.release, "machine": u.machine,
            "python": platform.python_version(), "numpy": np.__version__}


def host_id(facts: Mapping[str, str] | None = None) -> str:
    """``h`` and 16 hex characters of the sha256 of ``host_facts``."""
    body = json.dumps(dict(facts or host_facts()), sort_keys=True, separators=(",", ":")).encode()
    return "h" + hashlib.sha256(body).hexdigest()[:16]


def key(host: str, artifact_sha256: str, field: str) -> str:
    return f"latency/{host}/{artifact_sha256}/{field}"


@dataclass(frozen=True)
class LatencyResult:
    host: str
    artifact_sha256: str
    calls: int
    p50_ms: float
    p99_ms: float
    max_ms: float
    load1: float  # the 1 minute load average when it was measured
    measured_at: float  # unix seconds

    def metrics(self) -> dict[str, float]:
        return {key(self.host, self.artifact_sha256, f): float(getattr(self, f)) for f in FIELDS}

    def to_dict(self) -> dict[str, Any]:
        return {"host": self.host, "artifact_sha256": self.artifact_sha256, "calls": self.calls,
                "p50_ms": self.p50_ms, "p99_ms": self.p99_ms, "max_ms": self.max_ms, "load1": self.load1,
                "measured_at": self.measured_at}


def load1() -> float:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        return float("nan")


def sample_inputs(policy: Any, n: int, seed: int = 0) -> list[Any]:
    """``n`` inputs in the policy's observation spec: joint states spread around the policy's own normalization
    (its stats mean and std when it has them), zero images, no instruction."""
    import numpy as np

    from rplat.slots import PolicyInput

    rng = np.random.default_rng(seed)
    norm = getattr(policy, "header", {}).get("norm") if isinstance(getattr(policy, "header", None), dict) else None
    out = []
    for i in range(n):
        obs = {}
        for p in policy.observation_spec():
            if p.kind == "language":
                continue
            shape = ((p.history,) if p.history > 1 else ()) + tuple(p.shape)
            if p.kind == "image":
                obs[p.key] = np.zeros(shape, dtype=np.uint8)
            elif norm is not None and tuple(p.shape) == (len(norm["state_mean"]),):
                obs[p.key] = np.asarray(norm["state_mean"]) + rng.normal(size=shape) * np.asarray(norm["state_std"])
            else:
                obs[p.key] = rng.normal(0.0, 0.1, size=shape)
        out.append(PolicyInput(observations=obs, instruction="", time_ns=1_000_000_000 + i))
    return out


def benchmark(policy: Any, *, artifact_sha256: str, calls: int = 1000, warmup: int = 50, seed: int = 0,
              host: str | None = None, clock: Callable[[], int] = time.perf_counter_ns) -> LatencyResult:
    """Time ``calls`` inference calls after ``warmup`` untimed ones. The policy is reset first and after."""
    import numpy as np

    if isinstance(calls, bool) or not isinstance(calls, int) or calls < MIN_CALLS:
        raise ValueError(f"calls must be a whole number >= {MIN_CALLS}, got {calls!r}")
    if not isinstance(artifact_sha256, str) or not SHA_RE.match(artifact_sha256):
        raise ValueError("artifact_sha256 must be the 64 hex sha256 of the loaded artifact")
    loaded = getattr(policy, "artifact_sha256", None)
    if loaded != artifact_sha256:
        raise LatencyRefused(f"the policy holds artifact {str(loaded)[:12]}, not {artifact_sha256[:12]}: nothing "
                             "measured")
    inputs = sample_inputs(policy, warmup + calls, seed)
    policy.reset()
    for inp in inputs[:warmup]:
        policy.infer(inp)
    times = np.empty(calls)
    for i, inp in enumerate(inputs[warmup:]):
        a = clock()
        policy.infer(inp)
        times[i] = (clock() - a) / 1e6
    policy.reset()
    if not (np.all(np.isfinite(times)) and times.min() > 0):
        raise LatencyRefused("the clock did not move forward across a timed call (stuck or stepped back): nothing "
                             "measured")
    return LatencyResult(host=host or host_id(), artifact_sha256=artifact_sha256, calls=calls,
                         p50_ms=float(np.percentile(times, 50)), p99_ms=float(np.percentile(times, 99)),
                         max_ms=float(times.max()), load1=load1(), measured_at=time.time())


def record(meta: Any, checkpoint_id: str, result: LatencyResult, *, attempts: int = 20) -> Any:
    """Store ``result`` in the checkpoint's metrics, compare-and-set (another host's result written at the same
    time is kept, not overwritten). Refused for a checkpoint whose artifact is not the one measured."""
    from rplat.schema import Checkpoint
    from rplat.store.integrity import StaleVersion

    add = result.metrics()
    if not all(math.isfinite(v) for v in add.values()):
        raise ValueError("a latency result with a non-finite number is not stored")
    if why := _implausible(result.p50_ms, result.p99_ms, result.max_ms, result.calls):
        raise ValueError(f"a latency result that is not a measurement is not stored: {why}")
    for _ in range(attempts):
        ck, version = meta.get_versioned(Checkpoint, checkpoint_id)
        sha = ck.execution.extra.get("artifact_sha256")
        if sha != result.artifact_sha256:
            raise LatencyRefused(f"checkpoint {checkpoint_id} holds artifact {str(sha)[:12]}, the result was measured "
                                 f"on {result.artifact_sha256[:12]}: not stored")
        new = ck.model_copy(update={"metrics": {**dict(ck.metrics), **add}})
        try:
            return meta.put_expecting(new, version)
        except StaleVersion:
            continue
    raise RuntimeError(f"checkpoint {checkpoint_id} kept changing: the latency result was not stored")


def _implausible(p50: Any, p99: Any, mx: Any, calls: Any) -> str | None:
    """Why these numbers cannot come from timing real calls, or None: each finite and > 0, p50 <= p99 <= max."""
    vals = {"p50_ms": p50, "p99_ms": p99, "max_ms": mx, "calls": calls}
    for k, v in vals.items():
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            return f"{k} is {v!r}, not a finite number > 0"
    if not (p50 <= p99 <= mx):
        return f"p50 {p50}, p99 {p99} and max {mx} are not in order"
    return None


def latency_problem(ck: Any, *, rate_hz: float, host: str | None = None) -> str | None:
    """Why ``ck`` may not run at ``rate_hz`` on this host, by latency, or None."""
    host = host or host_id()
    sha = ck.execution.extra.get("artifact_sha256")
    if not isinstance(sha, str) or not SHA_RE.match(sha):
        return f"checkpoint {ck.id} states no artifact sha256: no latency result can be matched to it"
    if isinstance(rate_hz, bool) or not isinstance(rate_hz, (int, float)) or not (math.isfinite(rate_hz) and rate_hz > 0):
        return f"control rate {rate_hz!r} is not a number > 0"
    m = ck.metrics
    p99, calls = m.get(key(host, sha, "p99_ms")), m.get(key(host, sha, "calls"))
    if p99 is None or calls is None:
        others = sorted({k.split("/")[1] for k in m if k.startswith("latency/") and k.split("/")[1] != host})
        older = any(k.startswith(f"latency/{host}/") and not k.startswith(f"latency/{host}/{sha}/") for k in m)
        why = f"checkpoint {ck.id} has no latency result for this host ({host}) and its artifact {sha[:12]}"
        if older:
            why += "; the result on this host is for another artifact"
        if others:
            why += f"; results from other hosts ({', '.join(others)}) do not count here"
        return why + ": run `rplat checkpoint latency` on this host first"
    if calls < MIN_CALLS:
        return f"checkpoint {ck.id}: the latency result on {host} has {int(calls)} calls, fewer than {MIN_CALLS}"
    why = _implausible(m.get(key(host, sha, "p50_ms")), p99, m.get(key(host, sha, "max_ms")), calls)
    if why:
        return f"checkpoint {ck.id}: the latency result on {host} is not a measurement: {why}"
    budget = BUDGET_FRACTION * 1000.0 / float(rate_hz)
    if not (math.isfinite(p99) and p99 <= budget):
        return (f"checkpoint {ck.id}: inference p99 {p99:.3f} ms on {host} is above half the control period "
                f"({budget:.3f} ms at {rate_hz:g} Hz)")
    return None
