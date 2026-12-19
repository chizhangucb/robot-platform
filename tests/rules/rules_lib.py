"""Checks that replace prose rules. Each function takes a root so tests can feed it fixtures."""

import ast
import re
import subprocess
from pathlib import Path

EM_DASH = chr(0x2014)

VENDOR_SDKS = frozenset(
    {
        "boto3",
        "botocore",
        "sqlalchemy",
        "anthropic",
        "openai",
        "mujoco",
        "pymodbus",
        "asyncua",
        "lerobot",
        "torch",
        "mcap",
        "zmq",
        "supabase",
        "clickhouse_connect",
    }
)

# Files outside adapters that import a vendor SDK. Emptied by F07 and stays empty: no exceptions.
IMPORT_ALLOWLIST: frozenset[str] = frozenset()

SECRET_PATTERNS = {
    "aws-access-key-id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "sk-api-key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "jwt-service-key": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "private-key-header": re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"),
}


def tracked_files(root: Path) -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True).stdout.decode()
    return [root / p for p in out.split("\0") if p and (root / p).is_file()]


def read_text(path: Path) -> str | None:
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None


def rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def em_dash_findings(root: Path) -> list[str]:
    found = []
    for path in tracked_files(root):
        text = read_text(path)
        if text is None:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if EM_DASH in line:
                found.append(f"rule no-em-dash: {rel(root, path)}:{n}")
    return found


def commit_message_findings(root: Path, base: str, head: str = "HEAD") -> list[str]:
    log = subprocess.run(
        ["git", "log", "--format=%H%x00%B%x01", f"{base}..{head}"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout.decode()
    found = []
    for entry in log.split("\x01"):
        if "\0" not in entry:
            continue
        sha, body = entry.strip("\n").split("\0", 1)
        if EM_DASH in body:
            found.append(f"rule no-em-dash: commit message {sha[:10]}")
    return found


def imported_modules(source: str) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def vendor_imports(root: Path, src: str = "src/rplat", adapters: str = "src/rplat/adapters") -> dict[str, set[str]]:
    """Map of file (posix, relative to root) to vendor SDKs it imports, for files outside adapters."""
    result = {}
    for path in sorted((root / src).rglob("*.py")):
        if path.is_relative_to(root / adapters):
            continue
        hits = imported_modules(path.read_text(encoding="utf-8")) & VENDOR_SDKS
        if hits:
            result[rel(root, path)] = hits
    return result


def import_boundary_findings(root: Path, allowlist: frozenset[str] = IMPORT_ALLOWLIST) -> list[str]:
    violators = vendor_imports(root)
    found = []
    for file, sdks in violators.items():
        if file not in allowlist:
            found.append(f"rule import-boundary: {file} imports {', '.join(sorted(sdks))} outside rplat.adapters")
    for file in sorted(allowlist - violators.keys()):
        found.append(f"rule import-boundary: {file} no longer violates, remove it from IMPORT_ALLOWLIST")
    return found


# Only System 0 writes to motors. Files outside it that may call a motor-write method, each with why.
# Empty since F08: conformance writes to fakes go through rplat.safety.conformance, which refuses non-fakes.
MOTOR_WRITE_SAFE_DIR = "src/rplat/safety/"
MOTOR_WRITE_EXEMPT: dict[str, str] = {}

# The fake-only raw writes for slot conformance. Importable only from the conformance tests and System 0 itself.
FAKE_WRITES_MODULE = "rplat.safety.conformance"
FAKE_WRITES_ALLOWED = ("tests/conformance/", "src/rplat/safety/")


# calls that look a method up by a string: getattr(x, "act"), operator.methodcaller("act"), ...
NAME_LOOKUPS = frozenset({"getattr", "methodcaller", "attrgetter", "getattr_static"})


def motor_write_calls(source: str, names: frozenset[str]) -> list[tuple[int, str]]:
    """(line, name) for every reference to a marked method, called or not.

    Catches ``x.act(t)`` and also a method passed on by reference (``asyncio.to_thread(x.act, t)``,
    ``ex.submit``, ``Thread(target=x.write_output)``, ``map``, ``partial``, ``f = x.act``, a dict value, a
    callback argument), a lookup by string (``getattr(x, "act")``, ``methodcaller``, ``attrgetter``) and a class
    dict subscript (``vars(R)["act"]``). Defining a method (``def act``) is not a reference.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in names:
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.Call):
            f = node.func
            called = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if called in NAME_LOOKUPS:
                found += [(node.lineno, a.value) for a in node.args
                          if isinstance(a, ast.Constant) and a.value in names]
        elif isinstance(node, ast.Subscript):
            s = node.slice
            if isinstance(s, ast.Constant) and s.value in names:
                found.append((node.lineno, s.value))
    return sorted(set(found))


def motor_write_findings(root: Path, names: frozenset[str],
                         exempt: dict[str, str] | None = None) -> list[str]:
    exempt = MOTOR_WRITE_EXEMPT if exempt is None else exempt
    found = []
    for path in tracked_files(root):
        r = rel(root, path)
        if path.suffix != ".py" or r.startswith(MOTOR_WRITE_SAFE_DIR) or r in exempt:
            continue
        text = read_text(path)
        if text is None:
            continue
        for line, name in motor_write_calls(text, names):
            found.append(f"rule motor-write: {r}:{line} uses {name}; only rplat.safety (System 0) may")
    return found


# The Feetech bus's own writes, under the slot methods: a goal or torque write, a register transaction, a raw sync
# write. Only the adapters that implement them and System 0 may reach them; a station file calling
# ``robot._arm.write_goal`` or ``robot._arm.bus.sync_write`` would move an arm with no System 0 in the way.
BUS_WRITE_NAMES = frozenset({"write_goal", "write_torque", "transact", "sync_write",
                             "_write_goal", "_write_torque", "_transact", "_goal_rollback"})
BUS_WRITE_ALLOWED = ("src/rplat/adapters/", "src/rplat/safety/")
# Tests of the bus itself, each on FakeFeetechBus only, with why.
BUS_WRITE_EXEMPT: dict[str, str] = {
    "tests/adapters/fake_feetech/": "B13's bus tests: transactions, rollback and read back on FakeFeetechBus",
    "tests/lessons/calibration/test_register_writes_are_transactional_and_read_back.py":
        "the lesson that register writes roll back, on FakeFeetechBus",
}


def bus_write_findings(root: Path, exempt: dict[str, str] | None = None) -> list[str]:
    exempt = BUS_WRITE_EXEMPT if exempt is None else exempt
    found = []
    for path in tracked_files(root):
        r = rel(root, path)
        if path.suffix != ".py" or r.startswith(BUS_WRITE_ALLOWED) or r.startswith(tuple(exempt)):
            continue
        text = read_text(path)
        if text is None:
            continue
        for line, name in motor_write_calls(text, BUS_WRITE_NAMES):
            found.append(f"rule motor-write: {r}:{line} uses bus write {name}; only rplat.adapters and rplat.safety "
                         "may")
    return found


def _absolute(node: ast.ImportFrom, package: str) -> str:
    """The module an ImportFrom names, with a relative one resolved against ``package`` (dotted)."""
    if node.level == 0:
        return node.module or ""
    parts = package.split(".") if package else []
    base = parts[: len(parts) - (node.level - 1)] if node.level - 1 <= len(parts) else []
    return ".".join([*base, *([node.module] if node.module else [])])


def imports_fake_writes(source: str, package: str = "") -> bool:
    """``package`` is the dotted package of the file (``rplat.station`` for src/rplat/station/loop.py)."""
    pkg, _, leaf = FAKE_WRITES_MODULE.rpartition(".")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(a.name == FAKE_WRITES_MODULE or a.name.startswith(FAKE_WRITES_MODULE + ".")
                                                for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom):
            mod = _absolute(node, package)
            if mod == FAKE_WRITES_MODULE or mod.startswith(FAKE_WRITES_MODULE + ".") or (
                    mod == pkg and any(a.name == leaf for a in node.names)):
                return True
        if isinstance(node, ast.Call) and any(isinstance(a, ast.Constant) and a.value == FAKE_WRITES_MODULE
                                              for a in node.args):  # importlib.import_module("...")
            return True
        if isinstance(node, ast.Attribute) and node.attr == leaf:  # rplat.safety.conformance, safety.conformance
            v = node.value
            if (v.attr if isinstance(v, ast.Attribute) else getattr(v, "id", None)) == pkg.rpartition(".")[2]:
                return True
    return False


def fake_writes_findings(root: Path) -> list[str]:
    found = []
    for path in tracked_files(root):
        r = rel(root, path)
        if path.suffix != ".py" or r.startswith(FAKE_WRITES_ALLOWED):
            continue
        text = read_text(path)
        parts = Path(r).parent.parts
        package = ".".join(parts[1:] if parts[:1] == ("src",) else parts)
        if text is not None and imports_fake_writes(text, package):
            found.append(f"rule motor-write: {r} imports {FAKE_WRITES_MODULE}; only tests/conformance may")
    return found


# Resets of process wide safety state that exist for tests only (CHI-1178): ``reset_stations`` forgets every
# station's stop latch and every spent start token, ``TokenLedger.clear`` every spent token, and ``_PARTS`` is the
# station registry itself. In a process that hosts a station they hand out a clear latch for a station a person
# stopped and let a spent start token start motion again, so code under src/ never reaches them. The module that
# defines them and the package that re-exports ``reset_stations`` for tests are the only places they are named.
TEST_ONLY_RESETS = frozenset({"reset_stations", "_PARTS"})
TEST_ONLY_RESET_HOME: dict[str, str] = {
    "src/rplat/safety/stations.py": "defines reset_stations and the station registry",
    "src/rplat/safety/__init__.py": "re-exports reset_stations for tests",
}
# What holds spent start tokens: the process ledger, its class and the name System 0 keeps it under
TOKEN_LEDGERS = frozenset({"SPENT", "TokenLedger", "ledger"})


def _is_ledger(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id in TOKEN_LEDGERS
            or isinstance(node, ast.Attribute) and node.attr in TOKEN_LEDGERS)


def _ledger_name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr  # type: ignore[attr-defined]


def safety_reset_uses(source: str) -> list[tuple[int, str]]:
    """(line, name) for every reference to a tests-only safety reset: ``reset_stations`` or the registry ``_PARTS``
    (called or not, imported, looked up by string, a bare name after an import) and ``clear`` on a spent token
    ledger (``SPENT.clear()``, ``self.ledger.clear``, ``getattr(SPENT, "clear")``, ``TokenLedger.clear(x)``)."""
    found = list(motor_write_calls(source, TEST_ONLY_RESETS))
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in TEST_ONLY_RESETS:
            found.append((node.lineno, node.id))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            found += [(node.lineno, a.name.rsplit(".", 1)[-1]) for a in node.names
                      if a.name.rsplit(".", 1)[-1] in TEST_ONLY_RESETS]
        elif isinstance(node, ast.Attribute) and node.attr == "clear" and _is_ledger(node.value):
            found.append((node.lineno, f"{_ledger_name(node.value)}.clear"))
        elif isinstance(node, ast.Call):
            f = node.func
            called = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if (called in NAME_LOOKUPS and len(node.args) >= 2 and _is_ledger(node.args[0])
                    and isinstance(node.args[1], ast.Constant) and node.args[1].value == "clear"):
                found.append((node.lineno, f"{_ledger_name(node.args[0])}.clear"))
    return sorted(set(found))


def safety_reset_findings(root: Path, home: dict[str, str] | None = None) -> list[str]:
    home = TEST_ONLY_RESET_HOME if home is None else home
    found = []
    for path in tracked_files(root):
        r = rel(root, path)
        if path.suffix != ".py" or not r.startswith("src/") or r in home:
            continue
        text = read_text(path)
        if text is None:
            continue
        for line, name in safety_reset_uses(text):
            found.append(f"rule test-only-reset: {r}:{line} uses {name}, a safety reset for tests only; a run reads "
                         "its own station's latch and refuses while it is set (rplat.station.loop.stop_problems)")
    return found


def secret_findings(root: Path) -> list[str]:
    found = []
    for path in tracked_files(root):
        text = read_text(path)
        if text is None:
            continue
        for name, pattern in SECRET_PATTERNS.items():
            for m in pattern.finditer(text):
                n = text.count("\n", 0, m.start()) + 1
                found.append(f"rule no-secrets ({name}): {rel(root, path)}:{n}")
    return found


def env_ignore_findings(root: Path) -> list[str]:
    ignored = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=root).returncode == 0
    found = [] if ignored else ["rule no-secrets: .env is not git-ignored"]
    if any(p.name == ".env" for p in tracked_files(root)):
        found.append("rule no-secrets: .env is tracked")
    return found


#: the files that had a line over 120 when E501 was selected (``test_line_length_exemptions.py``): it only shrinks
LINE_LENGTH_BASELINE = "tests/rules/e501_baseline.txt"


def _baseline_at(root: Path, rev: str) -> set[str] | None:
    """The line length baseline at ``rev``; None when that revision has none."""
    got = subprocess.run(["git", "show", f"{rev}:{LINE_LENGTH_BASELINE}"], cwd=root, capture_output=True, text=True)
    if got.returncode != 0:
        return None
    return {line.strip() for line in got.stdout.splitlines() if line.strip()}


def line_length_baseline_findings(root: Path, base: str, head: str = "HEAD") -> list[str]:
    """A path in the line length baseline at ``head`` that the merge base of ``base`` and ``head`` did not list: the
    baseline only shrinks, so a wrapped file never comes back and no new file joins it."""
    fork = subprocess.run(["git", "merge-base", base, head], cwd=root, check=True, capture_output=True,
                          text=True).stdout.strip()
    before, after = _baseline_at(root, fork), _baseline_at(root, head)
    if before is None or after is None:  # the baseline is new in this change, or gone (nothing is exempt)
        return []
    return [f"rule line-length-baseline: {p} added to {LINE_LENGTH_BASELINE}" for p in sorted(after - before)]
