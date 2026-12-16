"""CI `changes` job: does this change need the timing shards? (CHI-1148)

Usage: python3 tests/rules/timing_paths.py --event EVENT --labels-json '["a","b"]' --base SHA --head SHA

Prints the decision and the paths that caused it, and writes ``timing=true|false`` to ``$GITHUB_OUTPUT``.
The timing shards (about 45 runner minutes) run when:
- the event is not a pull request (a push to main always runs them), or
- the PR carries the ``timing`` label, or
- any changed path is risky (RISKY below, or a timing test module, or a test kit a timing module uses), or
- anything is unclear: no base or head, a failed ``git diff``, unreadable labels. It fails toward running them.
The required ``ci`` job still runs every other test either way; only the timing shards are conditional.
Standard library only, so the job needs no install.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from timing_modules import is_timing  # noqa: E402

LABEL = "timing"

#: (path, why). A path ending in "/" is a folder: everything under it. Otherwise it is one file.
RISKY: tuple[tuple[str, str], ...] = (
    # code the 50 Hz loop, System 0, takeover and teleop run in (read from what the timing tests import)
    ("src/rplat/station/", "the control loop, collect, executor, agent: what the loop and jitter tests time"),
    ("src/rplat/safety/", "System 0, the stop latch, the watchdog: the stop budget is timed"),
    ("src/rplat/rescue/", "takeover, monitors, escalation: takeover bounds and monitor cost per tick are timed"),
    ("src/rplat/adapters/robot/", "the arms the loop drives (sim6, kinematic, feetech bus cycle)"),
    ("src/rplat/adapters/teleop/", "the leaders takeover and collect read each tick"),
    ("src/rplat/adapters/line_io/", "the line System 0 stops through"),
    ("src/rplat/adapters/sensors/", "the observation source a tick waits on"),
    ("src/rplat/slots/", "the contracts every tick passes through (Robot, Teleop, Policy)"),
    ("src/rplat/schema/", "the messages every tick builds and checks"),
    ("src/rplat/data/session.py", "the session writer and reader the loop records through"),
    ("src/rplat/data/index.py", "the session index the loop and takeover tests read"),
    ("src/rplat/data/loader.py", "the session loader the loop tests read"),
    ("src/rplat/stop_signals.py", "the stop signal System 0 listens on"),
    # how tests and CI decide what is timing
    ("tests/station/", "the timing folder: its tests and kits (loop_kit, collect_kit) are the timing tests"),
    ("tests/ci_shards.py", "decides which tests are timing and which shard runs them"),
    ("tests/timing_modules.py", "the rule for which test modules are timing modules"),
    ("tests/perf_retry.py", "the one retry timing tests get on CI"),
    ("tests/rules/shard_count.py", "the count check the timing shards are part of"),
    ("tests/rules/timing_paths.py", "this decision"),
    ("tests/rules/ci_gate.py", "the gate that accepts skipped timing shards"),
    # the environment every test runs in
    ("pyproject.toml", "pytest options, plugins and dependency pins"),
    ("uv.lock", "dependency versions"),
    (".python-version", "the interpreter the timings run on"),
    (".github/workflows/", "CI itself: a workflow change is proved on the full CI"),
)

#: any file with this name, wherever it is: fixtures and hooks every timing test inherits
RISKY_NAMES = ("conftest.py",)


class Decision:
    def __init__(self, timing: bool, reasons: list[str]):
        self.timing = timing
        self.reasons = reasons


def _table_match(path: str) -> str | None:
    for entry, why in RISKY:
        if path == entry or (entry.endswith("/") and path.startswith(entry)):
            return f"{path}: {why}"
    if Path(path).name in RISKY_NAMES:
        return f"{path}: a conftest.py applies to every test under it"
    return None


def _timing_sources(tests: Path) -> dict[str, str]:
    """Source of every timing module and every conftest.py (a conftest applies to the timing tests beside it)."""
    out: dict[str, str] = {}
    for p in sorted(tests.rglob("*.py")):
        rel = p.relative_to(tests)
        if p.name not in RISKY_NAMES and not (p.name.startswith("test_") and p.suffix == ".py"):
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if p.name in RISKY_NAMES or is_timing(rel, text):
            out[rel.as_posix()] = text
    return out


def _test_file_match(path: str, root: Path, cache: dict) -> str | None:
    """A changed file under tests/ that the table did not name: a timing test module, or a kit a timing module uses."""
    rel = Path(path).relative_to("tests")
    if rel.name.startswith("test_") and rel.suffix == ".py":
        f = root / path
        if not f.is_file():  # deleted or renamed away (a rename lists its new name too): nothing left to time
            return None
        if is_timing(rel, f.read_text(encoding="utf-8", errors="replace")):
            return f"{path}: a timing test module"
        return None
    if "sources" not in cache:
        cache["sources"] = _timing_sources(root / "tests")
    names = {rel.name, rel.stem if rel.suffix == ".py" else rel.name}
    for mod, text in cache["sources"].items():
        if any(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text) for n in names):
            return f"{path}: used by tests/{mod}, a timing module or conftest"
    return None


def decide(event: str, labels: list[str] | None, changed: list[str] | None, root: Path = ROOT) -> Decision:
    """``labels`` or ``changed`` is None when it could not be read: that runs the timing shards."""
    if event != "pull_request":
        return Decision(True, [f"event {event or '(none)'} is not a pull request: a push always runs timing"])
    if labels is None:
        return Decision(True, ["PR labels unreadable: running timing"])
    if LABEL in labels:
        return Decision(True, [f"the PR has the {LABEL!r} label"])
    if changed is None:
        return Decision(True, ["changed paths unreadable: running timing"])
    if not changed:
        return Decision(True, ["no changed paths found: running timing"])
    reasons, cache = [], {}
    for path in changed:
        why = _table_match(path)
        if why is None and path.startswith("tests/"):
            why = _test_file_match(path, root, cache)
        if why:
            reasons.append(why)
    if reasons:
        return Decision(True, reasons)
    return Decision(False, [f"{len(changed)} changed paths, none risky"])


def changed_paths(base: str, head: str, root: Path = ROOT) -> list[str] | None:
    if not re.fullmatch(r"[0-9a-f]{7,64}", base or "") or not re.fullmatch(r"[0-9a-f]{7,64}", head or ""):
        return None
    r = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "--no-renames", f"{base}...{head}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"git diff failed: {r.stderr.strip()}", file=sys.stderr)
        return None
    return [ln for ln in r.stdout.splitlines() if ln]


def parse_labels(raw: str) -> list[str] | None:
    try:
        v = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return v if isinstance(v, list) and all(isinstance(x, str) for x in v) else None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--event", default="")
    ap.add_argument("--labels-json", default="[]")
    ap.add_argument("--base", default="")
    ap.add_argument("--head", default="")
    a = ap.parse_args(argv[1:])
    try:
        changed = changed_paths(a.base, a.head) if a.event == "pull_request" else []
        d = decide(a.event, parse_labels(a.labels_json), changed)
    except Exception as e:  # anything unexpected runs the timing shards
        d = Decision(True, [f"decision failed ({type(e).__name__}: {e}): running timing"])
    verdict = "true" if d.timing else "false"
    print(f"timing={verdict}")
    for r in d.reasons:
        print(f"  {r}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"timing={verdict}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
