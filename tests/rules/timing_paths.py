"""CI `changes` job: does this change need the timing shards? (CHI-1148)

Usage: python3 tests/rules/timing_paths.py --event EVENT --labels-json '["a","b"]' --base SHA --head SHA

Prints the decision and the paths that caused it, and writes ``timing=true|false`` to ``$GITHUB_OUTPUT``.
The timing shards (about 45 runner minutes) run when:
- the event is not a pull request (a push to main always runs them), or
- the PR carries the ``timing`` label, or
- any changed path is risky: a fixed entry of RISKY below, or a file in the import closure of the timing tests (see
  ``closure``: every rplat module a timing test module or conftest imports, directly or through other modules, plus the
  kits and helpers under tests/ they import), or
- anything is unclear: no base or head, a failed ``git diff``, unreadable labels. It fails toward running them.
The required ``ci`` job still runs every other test either way; only the timing shards are conditional.
Standard library only, so the job needs no install.
"""

from __future__ import annotations

import argparse
import ast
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
    # Folders the loop, System 0, takeover and teleop run in. A floor under the derived closure: code reached only
    # through a string (a registry name, a config entry) never shows up as an import.
    ("src/rplat/station/", "the control loop, collect, executor, agent: what the loop and jitter tests time"),
    ("src/rplat/safety/", "System 0, the stop latch, the watchdog: the stop budget is timed"),
    ("src/rplat/rescue/", "takeover, monitors, escalation: takeover bounds and monitor cost per tick are timed"),
    ("src/rplat/adapters/robot/", "the arms the loop drives (sim6, kinematic, feetech bus cycle)"),
    ("src/rplat/adapters/teleop/", "the leaders takeover and collect read each tick"),
    ("src/rplat/adapters/line_io/", "the line System 0 stops through"),
    ("src/rplat/adapters/sensors/", "the observation source a tick waits on"),
    ("src/rplat/slots/", "the contracts every tick passes through (Robot, Teleop, Policy)"),
    ("src/rplat/schema/", "the messages every tick builds and checks"),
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


#: Code that loads modules by name at run time, so an import scan cannot see them. (trigger file in the closure, files
#: it then pulls in, why). Paths are relative to the repo root.
DYNAMIC: tuple[tuple[str, str, str], ...] = (
    ("src/rplat/slots/registry.py", "src/rplat/adapters/*/[!_]*.py", "adapter discovery imports every public adapter module"),
    ("src/rplat/slots/registry.py", "src/rplat/adapters/*/__init__.py", "adapter discovery imports every adapter slot package"),
    ("src/rplat/cli/__init__.py", "src/rplat/cli/*.py", "the CLI imports every subcommand module"),
    ("src/rplat/api/app.py", "src/rplat/api/routes/*.py", "the API imports every route module"),
    ("src/rplat/data/export/__init__.py", "src/rplat/data/export/*.py", "export loads a format module by name"),
)


def _parse_imports(path: Path) -> list[tuple[int, str, list[str]]]:
    """(level, module, names) for every import statement in the file, lazy ones inside functions included."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [(0, a.name, []) for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            out.append((n.level, n.module or "", [a.name for a in n.names]))
    return out


def _src_module_files(src: Path, dotted: str) -> list[Path]:
    """Files that importing ``dotted`` (under src/) loads: the module and each parent package's __init__."""
    parts = dotted.split(".")
    found = []
    for k in range(1, len(parts) + 1):
        base = src.joinpath(*parts[:k])
        if (base / "__init__.py").is_file():
            found.append(base / "__init__.py")
        if k == len(parts) and base.with_suffix(".py").is_file():
            found.append(base.with_suffix(".py"))
    return found


def closure(root: Path) -> dict[str, str]:
    """Every file whose change can change what a timing test runs: {repo-relative path: why}.

    Seeds: each timing test module (``is_timing``) and each conftest.py under tests/. From a file, follow its imports:
    an ``rplat.*`` import to the module under src/ (and its parent packages' __init__), a name that is the stem of a
    file under tests/ to that file (kits, helpers: tests/ directories are on sys.path, so a bare ``import loop_kit``
    works). Repeat until nothing new. Static imports only; lazy imports inside functions count. A file that does not
    parse raises, which the caller turns into running timing.
    """
    src, tests = root / "src", root / "tests"
    by_stem: dict[str, list[Path]] = {}
    for p in tests.rglob("*.py"):
        by_stem.setdefault(p.stem, []).append(p)
    seen: dict[Path, str] = {}
    todo: list[Path] = []
    for p in sorted(tests.rglob("*.py")):
        rel = p.relative_to(tests)
        if p.name in RISKY_NAMES:
            seen[p] = "a conftest.py applies to the timing tests beside it"
        elif p.name.startswith("test_") and is_timing(rel, p.read_text(encoding="utf-8", errors="replace")):
            seen[p] = "a timing test module"
        else:
            continue
        todo.append(p)
    def add(f: Path, why: str) -> None:
        if f not in seen:
            seen[f] = why
            todo.append(f)

    while todo:
        cur = todo.pop()
        rel_cur = cur.relative_to(root).as_posix()
        for trigger, pattern, why in DYNAMIC:
            if rel_cur == trigger:
                for f in sorted(root.glob(pattern)):
                    add(f, f"{why} ({trigger} is imported by a timing test)")
        pkg = cur.relative_to(src).parent.parts if cur.is_relative_to(src) else ()
        for level, module, names in _parse_imports(cur):
            cands: list[str] = []
            if level:  # relative import inside src/
                base = list(pkg[: len(pkg) - (level - 1)])
                mod = ".".join(base + ([module] if module else []))
                cands.append(mod)
                cands += [f"{mod}.{n}" for n in names]
            else:
                cands.append(module)
                cands += [f"{module}.{n}" for n in names]
            for dotted in cands:
                if not dotted:
                    continue
                for f in _src_module_files(src, dotted) if dotted.split(".")[0] == "rplat" else []:
                    add(f, f"imported by {rel_cur}")
                if cur.is_relative_to(tests):
                    for comp in {dotted.split(".")[-1], dotted.split(".")[0]}:
                        for f in by_stem.get(comp, []):
                            if f.name != "conftest.py":
                                add(f, f"used by {rel_cur}")
    return {p.relative_to(root).as_posix(): why for p, why in seen.items()}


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
    reasons, derived = [], None
    for path in changed:
        why = _table_match(path)
        if why is None and (path.startswith("tests/") or path.startswith("src/")) and path.endswith(".py"):
            if derived is None:
                derived = closure(root)
            if path in derived:
                why = f"{path}: {derived[path]}"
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
