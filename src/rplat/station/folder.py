"""A station's work folder: its approved calibration file and its sim calibration device.

The folder is keyed by workspace and station id, ``work/stations/<ws>/<station id>``, so a station of the same name
in another workspace never shares it (CHI-1147). Fleet stations keep their own folder
(``rplat.fleet.template.station_dir``).

Folders made before were keyed by station name only, ``work/stations/<name>``, one folder for every workspace.
Opening a ``Platform`` moves each of them once, before any station can be made, so only stations that existed before
the upgrade own them. A folder's owners are every station of that name and every workspace and station whose approved
calibration it holds. Each owner gets its own folder with its approved calibration and a copy of the device as it last
was, so it reads what it read before. A folder that already exists is never overwritten. The old calibration and device
are then kept, untouched, under ``work/stations-by-name/<name>``; nothing reads them again.
"""
from __future__ import annotations

import fcntl
import os
import shutil
from pathlib import Path
from typing import Any

from rplat.schema import Station, is_id

ROOT = "stations"
KEPT = "stations-by-name"
PARTS = ("calibration", "device")


def station_folder(platform: Any, workspace_id: str, station_id: str) -> Path:
    """The work folder of station ``station_id`` in ``workspace_id``, made if missing."""
    if not is_id(workspace_id, "ws") or not is_id(station_id, "sta"):
        raise ValueError(f"a station folder needs a ws_ and a sta_ id, got {workspace_id!r}, {station_id!r}")
    return platform.workdir(ROOT, workspace_id, station_id)


def _dirs(d: Path) -> list[Path]:
    try:
        return [c for c in d.iterdir() if c.is_dir() and not c.is_symlink()]
    except FileNotFoundError:  # moved by another process meanwhile
        return []


def _name_keyed(root: Path) -> list[str]:
    """The name of every folder under ``root`` that holds a calibration or device folder and is not ``<ws>/<sta>``,
    deepest first: a station name may hold ``/`` (``cell/01`` sits inside ``cell``), start with ``.`` or look like a
    workspace id. A calibration or device folder never holds one of its own, so one that does is a station's folder
    (a station named ``cell/device``), moved before ``cell``."""
    found, todo = [], _dirs(root)
    while todo:
        d = todo.pop()
        rel = d.relative_to(root)
        if len(rel.parts) == 2 and is_id(rel.parts[0], "ws") and is_id(rel.parts[1], "sta"):
            continue
        kids = _dirs(d)
        if any(k.name in PARTS for k in kids):
            found.append(rel)
        todo.extend(kids)
    return [r.as_posix() for r in sorted(found, key=lambda r: (-len(r.parts), r.as_posix()))]


def _owners(meta: Any, old: Path, name: str) -> list[tuple[str, str]]:
    """(workspace id, station id) of every station named ``name`` and of every approved calibration ``old`` holds."""
    cal = old / "calibration"
    held = [(ws.name, sta.name) for ws in sorted(_dirs(cal)) if is_id(ws.name, "ws")
            for sta in sorted(_dirs(ws)) if is_id(sta.name, "sta")]
    named = [(s.workspace_id, s.id) for s in getattr(meta, "store", meta).find(Station, name=name)]
    return sorted(set(held) | set(named))


def move_name_keyed(home: str | Path, meta: Any) -> list[str]:
    """Move every folder under ``home``'s ``work/stations`` still keyed by station name to its owners (see the
    module); ``meta`` is the store that holds its stations. Safe to run from several processes at once: the move runs
    under a lock, and a folder moved already is gone. Returns the names moved."""
    work = Path(home) / "work"
    root = work / ROOT
    if not root.is_dir() or not _name_keyed(root):
        return []
    fd = os.open(work / f".{ROOT}.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        moved = []
        for name in _name_keyed(root):  # again, under the lock: another process may have moved them meanwhile
            old = root / name
            if not any((old / p).is_dir() for p in PARTS):
                continue  # what looked like its device was a deeper station's folder, moved just now
            for ws, sta in _owners(meta, old, name):
                dest = root / ws / sta
                if dest.is_dir() and any(dest.iterdir()):
                    continue  # it has a folder of its own already: never overwritten
                stage = work / f".{ROOT}-moving" / f"{ws}-{sta}"
                shutil.rmtree(stage, ignore_errors=True)  # left by a move that stopped part way
                stage.mkdir(parents=True)
                if (old / "calibration" / ws / sta).is_dir():
                    shutil.copytree(old / "calibration" / ws / sta, stage / "calibration" / ws / sta)
                if (old / "device").is_dir():
                    shutil.copytree(old / "device", stage / "device")
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage, dest)  # whole or not at all; an empty dest (made, never written) is replaced
            kept = work / KEPT / name
            n = 1
            while kept.exists():
                n += 1
                kept = work / KEPT / f"{name}.{n}"
            kept.mkdir(parents=True)
            for p in PARTS:
                if (old / p).is_dir():
                    os.replace(old / p, kept / p)
            d = old
            while d != root:  # the old folder, and any folder a name with / made, once nothing else is in it
                try:
                    d.rmdir()
                except OSError:
                    break
                d = d.parent
            moved.append(name)
        return moved
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
