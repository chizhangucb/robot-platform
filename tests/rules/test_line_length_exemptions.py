"""The line length exemptions only shrink. Ruff holds every file to 120 columns (E501) except those listed under
``[tool.ruff.lint.per-file-ignores]`` in ``pyproject.toml``, which predate the rule. That list is exactly the
baseline (``e501_baseline.txt``), and the baseline is exactly the files with a line over 120, read with no config and
no ``noqa`` (so a file-level ``noqa``, another config or ``extend-per-file-ignores`` hides nothing). A file wrapped
comes off both. The baseline never gains a path against the merge base (``line_length_baseline.py``, run in CI's
lint job).
"""
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

from rules_lib import LINE_LENGTH_BASELINE, line_length_baseline_findings

ROOT = Path(__file__).resolve().parents[2]


def _lint() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["ruff"]["lint"]


def _exempt() -> set[str]:
    return {path for path, rules in _lint().get("per-file-ignores", {}).items() if "E501" in rules}


def _baseline() -> set[str]:
    return {line.strip() for line in (ROOT / LINE_LENGTH_BASELINE).read_text().splitlines() if line.strip()}


def _long_files() -> set[str]:
    """Every file with a line Ruff flags as over 120, with no config and no ``noqa`` (so no exemption)."""
    out = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--isolated", "--ignore-noqa", "--select", "E501", "--line-length",
         "120", "--output-format", "concise", "--exit-zero", "--no-cache", "."],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return {line.split(":", 1)[0] for line in out.splitlines() if ": E501 " in line}


def test_e501_is_selected():
    assert "E501" in _lint()["select"]


def test_the_exemptions_are_the_baseline():
    exempt, base = _exempt(), _baseline()
    assert not exempt - base, f"never add a file to the E501 exemptions: wrap its long lines: {sorted(exempt - base)}"
    assert not base - exempt, f"take these off {LINE_LENGTH_BASELINE} too: {sorted(base - exempt)}"


def test_the_baseline_is_every_file_with_a_long_line():
    long, base = _long_files(), _baseline()
    assert not long - base, f"lines over 120 (noqa and other configs count): wrap them: {sorted(long - base)}"
    assert not base - long, f"no line over 120 left (or gone): take these off the exemptions: {sorted(base - long)}"


# ---------------------------------------------------------------- the baseline never grows against the merge base


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, paths: list[str] | None) -> str:
    f = repo / LINE_LENGTH_BASELINE
    if paths is None:
        f.unlink(missing_ok=True)
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("".join(p + "\n" for p in paths))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "c")
    return _git(repo, "rev-parse", "HEAD")


def _repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    return tmp_path


def test_a_path_added_to_the_baseline_is_a_finding(tmp_path):
    repo = _repo(tmp_path)
    base = _commit(repo, ["a.py"])
    head = _commit(repo, ["a.py", "b.py"])
    assert line_length_baseline_findings(repo, base, head) == [
        f"rule line-length-baseline: b.py added to {LINE_LENGTH_BASELINE}"]


def test_a_wrapped_file_that_comes_back_is_a_finding(tmp_path):
    repo = _repo(tmp_path)
    _commit(repo, ["a.py", "b.py"])
    base = _commit(repo, ["a.py"])  # b.py was wrapped and came off on main
    head = _commit(repo, ["a.py", "b.py"])
    assert line_length_baseline_findings(repo, base, head) == [
        f"rule line-length-baseline: b.py added to {LINE_LENGTH_BASELINE}"]


def test_a_baseline_that_shrinks_or_is_new_is_no_finding(tmp_path):
    repo = _repo(tmp_path)
    none = _commit(repo, None)
    first = _commit(repo, ["a.py", "b.py"])
    assert line_length_baseline_findings(repo, none, first) == []  # the change that brings it in
    assert line_length_baseline_findings(repo, first, _commit(repo, ["a.py"])) == []
