"""Simulation assets written for rplat (MJCF), each pinned by sha256 in ``pins.json``.

``asset_path(name)`` returns the file only when its bytes match the pin, so a simulated cell cannot drift or be
swapped unnoticed: a changed file is refused with both hashes named. Changing an asset on purpose means updating
its pin in the same commit (``python -m rplat.assets`` prints the current hashes).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS_FILE = HERE / "pins.json"


class AssetMismatch(RuntimeError):
    """An asset whose bytes do not match its pinned hash, or that has no pin."""


def pins() -> dict[str, str]:
    return json.loads(PINS_FILE.read_text(encoding="utf-8"))


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def asset_path(name: str, root: Path = HERE, pinned: dict[str, str] | None = None) -> Path:
    """The path of asset ``name`` under ``root``, after checking its sha256 against the pin."""
    want = (pins() if pinned is None else pinned).get(name)
    if want is None:
        raise AssetMismatch(f"asset {name!r} has no pinned hash in {PINS_FILE.name}")
    path = root / name
    if not path.is_file():
        raise AssetMismatch(f"asset {name!r} is missing from {root}")
    got = sha256_of(path)
    if got != want:
        raise AssetMismatch(f"asset {name!r} does not match its pin: file {got}, pinned {want}")
    return path


def checked_bytes(name: str, root: Path = HERE, pinned: dict[str, str] | None = None) -> bytes:
    """The bytes of asset ``name`` under ``root``, read once and checked against the pin: what is checked is what is
    used (a file swapped between a check and a second read is never loaded)."""
    want = (pins() if pinned is None else pinned).get(name)
    if want is None:
        raise AssetMismatch(f"asset {name!r} has no pinned hash in {PINS_FILE.name}")
    path = root / name
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        raise AssetMismatch(f"asset {name!r} is missing from {root}") from None
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise AssetMismatch(f"asset {name!r} does not match its pin: file {got}, pinned {want}")
    return data


def current() -> dict[str, str]:
    """The hash of every asset file now on disk (used to write the pins)."""
    return {p.name: sha256_of(p) for p in sorted(HERE.glob("*.xml"))}


if __name__ == "__main__":
    print(json.dumps(current(), indent=2, sort_keys=True))
