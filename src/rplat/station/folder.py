"""A station's work folder: its approved calibration file and its sim calibration device.

The folder is keyed by workspace and station id, ``work/stations/<ws>/<station id>``, so a station of the same name
in another workspace never shares it (CHI-1147). Fleet stations keep their own folder
(``rplat.fleet.template.station_dir``).

Folders made before were keyed by station name only, ``work/stations/<name>``, one folder for every workspace. The
first ``station_folder`` call moves each of them once: every workspace and station whose approved calibration it holds
gets its own folder with that calibration and a copy of the device as it last was, so each owner reads what it read
before. A folder that already exists is never overwritten. The old folder is then kept, untouched, under
``work/stations/.moved/<name>``; nothing reads it again.
"""
from __future__ import annotations

import fcntl
import os
import shutil
from pathlib import Path
from typing import Any

from rplat.schema import is_id

ROOT = "stations"
MOVED = ".moved"


def station_folder(platform: Any, workspace_id: str, station_id: str) -> Path:
    """The work folder of station ``station_id`` in ``workspace_id``, made if missing, after moving any folder still
    keyed by name."""
    if not is_id(workspace_id, "ws") or not is_id(station_id, "sta"):
        raise ValueError(f"a station folder needs a ws_ and a sta_ id, got {workspace_id!r}, {station_id!r}")
    move_name_keyed(Path(platform.home) / "work" / ROOT)
    return platform.workdir(ROOT, workspace_id, station_id)


def _name_keyed(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and not is_id(p.name, "ws"))


def _owners(old: Path) -> list[tuple[str, str]]:
    """The (workspace id, station id) pairs whose approved calibration ``old`` holds (``calibration/<ws>/<sta>/``)."""
    cal = old / "calibration"
    if not cal.is_dir():
        return []
    return [(ws.name, sta.name) for ws in sorted(cal.iterdir()) if ws.is_dir() and is_id(ws.name, "ws")
            for sta in sorted(ws.iterdir()) if sta.is_dir() and is_id(sta.name, "sta")]


def move_name_keyed(root: Path) -> list[str]:
    """Move every folder under ``root`` still keyed by station name to its owners (see the module). Safe to run from
    several processes at once: the move runs under a lock, and a folder moved already is gone. Returns the names
    moved."""
    if not _name_keyed(root):
        return []
    fd = os.open(root / ".move.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        moved = []
        for old in _name_keyed(root):  # again, under the lock: another process may have moved them meanwhile
            for ws, sta in _owners(old):
                dest = root / ws / sta
                if dest.exists() and any(dest.iterdir()):
                    continue  # it has a folder of its own already: never overwritten
                stage = root / f".moving-{ws}-{sta}"
                shutil.rmtree(stage, ignore_errors=True)  # left by a move that stopped part way
                shutil.copytree(old / "calibration" / ws / sta, stage / "calibration" / ws / sta)
                if (old / "device").is_dir():
                    shutil.copytree(old / "device", stage / "device")
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage, dest)  # whole or not at all; an empty dest (made, never written) is replaced
            kept = root / MOVED / old.name
            n = 1
            while kept.exists():
                n += 1
                kept = root / MOVED / f"{old.name}.{n}"
            kept.parent.mkdir(parents=True, exist_ok=True)
            os.replace(old, kept)
            moved.append(old.name)
        return moved
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
