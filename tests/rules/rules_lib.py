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
    }
)

# Files outside adapters that import a vendor SDK today. Only ever shrinks. F07 empties it.
IMPORT_ALLOWLIST = frozenset(
    {
        "src/rplat/store/blob.py",
        "src/rplat/store/meta.py",
    }
)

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
