"""How fast is this runner? A calibration every timing job prints first, and every loop lateness test reports
against (CHI-1021).

GitHub's hosted runners come in speed classes far apart, and a CI log does not name the CPU. A loop lateness test
that fails says nothing about whether the loop got slower or the runner was slow. So each timing job runs this module
first (``python tests/timing_calibration.py --out calibration.json``); it prints the CPU and three numbers, and the
job points ``RPLAT_TIMING_CALIBRATION`` at the file. Off CI, or with no file, the numbers are measured on first use.

The numbers, none of which runs the control loop (a slower loop must never read as a slower runner):

- ``py_ms``: a fixed pure Python workload, median of 7. The interpreter's speed on this CPU.
- ``tick_ms``: what a 50 Hz sim6 tick asks of the machine besides the loop itself: read the arm, render the three
  cameras, JPEG encode each, all on one thread. p50 and p90 of 60. Since CHI-1155 a real-time session draws the
  cameras in a worker process, off the loop's thread, so this is the machine's speed, not the loop's tick.
- ``wake_ms``: how late a thread that sleeps until a 50 Hz deadline (sleep, then spin the last 2 ms) wakes, with no
  work at all, over 3 s. The runner's own noise (its daemons), not ours.

The runner is ``slow`` when the cell's own tick work would leave the loop no room: ``tick_ms`` p50 over
``SLOW_TICK_MS``. Before CHI-1155 the loop drew the cameras itself and could not hold 50 Hz on such a runner however
healthy it was; now the camera worker does, and the loop is expected to hold its limit there too. ``check_lateness``
fails either way and says so with the numbers; CI reruns it once on a fresh runner (``tests/fresh_retry.py``). The
limit and the slack never move with the calibration.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ENV = "RPLAT_TIMING_CALIBRATION"
#: every loop lateness check appends its line here when set (CI prints the file at the end of each timing job)
PERF_LOG_ENV = "RPLAT_PERF_LOG"
PERIOD_MS = 20.0  # 50 Hz, the rate every loop lateness test runs at
#: tick work at or over this leaves the loop under a quarter of the 20 ms period for everything else in a tick. The
#: hosted runners come in two classes 2x apart (CI run 49812676199, 2026-12-16): AMD EPYC 9V45 measures tick p50
#: 10.0 ms and holds 50 Hz (lateness p99 0.2 ms); AMD EPYC 7763 measures 19.5 ms, nearly the whole period, and its
#: loop runs a period late (p99 20.0 ms)
SLOW_TICK_MS = 15.0
#: the CI slack every loop lateness limit gets: shared runners are noisier than a bench machine. Not calibrated.
CI_SLACK = 2.0

_cached: dict[str, Any] | None = None


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            return (
                subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
                ).stdout.strip()
                or "unknown"
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or "unknown"


def _usable_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 0


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, round(q / 100 * (len(s) - 1))))]


def _py_ms() -> float:
    runs = []
    for _ in range(7):
        t = time.perf_counter()
        s = 0
        for i in range(200_000):
            s += i * i % 7
        runs.append((time.perf_counter() - t) * 1e3)
    return statistics.median(runs)


def _tick_ms(n: int = 60) -> list[float]:
    import io

    import numpy as np
    from PIL import Image

    from rplat.station.discovery import SimStation, SimWiring

    sim = SimStation(SimWiring(control_hz=50.0), allow_fakes=True, camera_worker=False).open()  # drawn here
    try:
        out = []
        for i in range(n + 5):
            t = time.perf_counter()
            sim.robot.observe()
            for key, s in sim.sensors.read().items():
                if key.startswith("cam_"):
                    Image.fromarray(np.asarray(s.data, dtype=np.uint8)).save(io.BytesIO(), format="JPEG", quality=90)
            if i >= 5:  # the first reads warm the renderer
                out.append((time.perf_counter() - t) * 1e3)
        return out
    finally:
        sim.close()


def _wake_ms(seconds: float = 3.0) -> list[float]:
    period, spin = round(PERIOD_MS * 1e6), 2_000_000
    t0 = time.monotonic_ns() + period
    out = []
    for k in range(round(seconds * 1e3 / PERIOD_MS)):
        due = t0 + k * period
        left = due - time.monotonic_ns()
        if left > spin:
            time.sleep((left - spin) / 1e9)
        while time.monotonic_ns() < due:
            pass
        out.append((time.monotonic_ns() - due) / 1e6)
    return out


def measure() -> dict[str, Any]:
    tick, wake = _tick_ms(), _wake_ms()
    return {
        "cpu_model": cpu_model(),
        "cpus": _usable_cpus(),
        "load_1m": round(os.getloadavg()[0], 2),
        "py_ms": round(_py_ms(), 2),
        "tick_ms": {"p50": round(_pct(tick, 50), 3), "p90": round(_pct(tick, 90), 3), "max": round(max(tick), 3)},
        "wake_ms": {"p50": round(_pct(wake, 50), 3), "p99": round(_pct(wake, 99), 3), "max": round(max(wake), 3)},
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def runner_class(cal: dict[str, Any]) -> str:
    """``slow`` or ``normal``; a calibration that cannot be read is ``unknown``, never ``normal``."""
    try:
        tick = float(cal["tick_ms"]["p50"])
    except (KeyError, TypeError, ValueError):
        return "unknown"
    if tick != tick or tick <= 0:  # NaN or nonsense
        return "unknown"
    return "slow" if tick >= SLOW_TICK_MS else "normal"


def calibration() -> dict[str, Any]:
    """The job's calibration file if ``RPLAT_TIMING_CALIBRATION`` names one, else measured here, once per process.
    A file that is named but cannot be read is measured again here, and says so."""
    global _cached
    if _cached is not None:
        return _cached
    path = os.environ.get(ENV)
    cal: dict[str, Any] | None = None
    if path:
        try:
            cal = json.loads(Path(path).read_text(encoding="utf-8"))
            cal["source"] = "job start"
        except (OSError, ValueError, TypeError) as e:
            cal = {**measure(), "source": f"measured in the test ({path} unreadable: {e})"}
    if cal is None:
        cal = {**measure(), "source": "measured in the test"}
    cal["class"] = runner_class(cal)
    _cached = cal
    return cal


def runner_line(cal: dict[str, Any]) -> str:
    def get(*keys: str) -> Any:
        v: Any = cal
        for k in keys:
            v = v.get(k) if isinstance(v, dict) else None
        return "?" if v is None else v

    return (
        f"runner {get('class')}: {get('cpu_model')}, {get('cpus')} cpus, py {get('py_ms')} ms, tick p50 "
        f"{get('tick_ms', 'p50')} p90 {get('tick_ms', 'p90')} ms of a {PERIOD_MS:g} ms period, wake p99 "
        f"{get('wake_ms', 'p99')} max {get('wake_ms', 'max')} ms ({get('source')})"
    )


def slack() -> float:
    return CI_SLACK if os.environ.get("CI") else 1.0


def check_lateness(what: str, p99_ms: float, limit_ms: float, detail: Any = None) -> None:
    """Assert a loop lateness p99 is under ``limit_ms`` (times the CI slack on CI). Logs one line either way; a
    failure names the runner's calibration and what it means. The limit never moves with the calibration."""
    cap = limit_ms * slack()
    ok = p99_ms == p99_ms and p99_ms < cap  # a NaN p99 fails
    log = os.environ.get(PERF_LOG_ENV)
    if ok and not log:
        return  # nothing to say: no calibration measured for a pass off CI
    cal = calibration()
    line = f"perf {what}: lateness p99 {p99_ms:.3f} ms, limit {cap:g} ms; {runner_line(cal)}"
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{os.environ.get('PYTEST_CURRENT_TEST', '').split(' ')[0]} {line}\n")
    if ok:
        return
    if cal["class"] == "slow":
        why = (
            f"this runner is below the calibrated floor: drawing sim6's cameras takes {cal['tick_ms']['p50']} ms "
            f"of the {PERIOD_MS:g} ms period (slow at {SLOW_TICK_MS:g} ms or more). The camera worker draws them "
            "off the loop's thread (CHI-1155), so the loop should hold its limit even here: a 2 vCPU runner this "
            "slow leaves the loop and the worker one CPU each. On CI the fresh-runner retry reruns this test once"
        )
    elif cal["class"] == "normal":
        why = "this runner calibrated normal, so the lateness is the loop's, not the runner's"
    else:
        why = "this runner's calibration could not be read"
    raise AssertionError(f"{line}\n{why}\n{detail!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="write the calibration here as JSON")
    a = ap.parse_args(argv)
    cal = measure()
    cal["class"] = runner_class(cal)
    print(f"timing calibration: {runner_line({**cal, 'source': 'job start'})}; load {cal['load_1m']}")
    if a.out:
        a.out.write_text(json.dumps(cal, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
