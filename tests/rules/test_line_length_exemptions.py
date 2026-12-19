"""The line length exemptions only shrink. Ruff holds every file to 120 columns (E501) except those listed under
``[tool.ruff.lint.per-file-ignores]`` in ``pyproject.toml``, which predate the rule. The list never grows past the
frozen baseline (``e501_baseline.txt``, the files that had a long line when E501 was selected), and a file on it
still has a line Ruff flags: once wrapped, it comes off the list.
"""
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path(__file__).with_name("e501_baseline.txt")


def _exempt() -> set[str]:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    ignores = cfg["tool"]["ruff"]["lint"].get("per-file-ignores", {})
    return {path for path, rules in ignores.items() if "E501" in rules}


def _baseline() -> set[str]:
    return {line.strip() for line in BASELINE.read_text().splitlines() if line.strip()}


def _flagged(paths: set[str]) -> set[str]:
    """The files among ``paths`` with a line Ruff flags as over 120, read with no config (so no exemption)."""
    out = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--isolated", "--select", "E501", "--line-length", "120",
         "--output-format", "concise", "--exit-zero", "--no-cache", *sorted(p for p in paths if (ROOT / p).is_file())],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return {line.split(":", 1)[0] for line in out.splitlines() if ": E501 " in line}


def test_e501_is_selected():
    assert "E501" in tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["ruff"]["lint"]["select"]


def test_no_file_is_added_to_the_line_length_exemptions():
    added = sorted(_exempt() - _baseline())
    assert not added, f"never add a file to the E501 exemptions: wrap its long lines instead: {added}"


def test_every_exempt_file_still_has_a_long_line():
    exempt = _exempt()
    stale = sorted(exempt - _flagged(exempt))
    assert not stale, f"no line over 120 left (or the file is gone): take these off the E501 exemptions: {stale}"
