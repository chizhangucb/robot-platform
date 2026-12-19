"""A station's work folder: its approved calibration file and its sim calibration device.

The folder is keyed by workspace and station id, ``work/stations/<ws>/<station id>``, so a station of the same name
in another workspace never shares it (CHI-1147). Fleet stations keep their own folder
(``rplat.fleet.template.station_dir``).

Folders made before were keyed by station name only, ``work/stations/<name>``, one folder for every workspace.
Opening a ``Platform`` moves each of them to its owners. A folder's owners are every workspace and station whose
approved calibration it holds, and every station of that name made before this home was first opened by this code
(``.stations.first-open`` in the home holds the time). So a folder that appears later (a process on the old code, a
restored backup) gives a station made since nothing unless it holds that station's approved calibration. Each owner
gets its own folder with its approved calibration and a copy of the device as it last was, so it reads what it read
before. A folder that already exists is never overwritten. The old calibration and device are then kept, untouched,
under ``work/stations-by-name/<name>`` (``/`` written ``%2F``, a long name cut and hashed, the whole name in
``.name``); nothing reads them again.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rplat.schema import Station, is_id, now

ROOT = "stations"
KEPT = "stations-by-name"
PARTS = ("calibration", "device")
FIRST_OPEN = f".{ROOT}.first-open"
KEPT_MAX = 200  # bytes of a kept folder's name, room left for a .<n> under the usual 255
NO_LINKS = {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}  # a filesystem with no hard links (FAT, exFAT)


def station_folder(platform: Any, workspace_id: str, station_id: str) -> Path:
    """The work folder of station ``station_id`` in ``workspace_id``, made if missing."""
    if not is_id(workspace_id, "ws") or not is_id(station_id, "sta"):
        raise ValueError(f"a station folder needs a ws_ and a sta_ id, got {workspace_id!r}, {station_id!r}")
    return platform.workdir(ROOT, workspace_id, station_id)


def _dirs(d: Path) -> list[Path]:
    try:
        with os.scandir(d) as it:
            return [Path(e.path) for e in it if e.is_dir(follow_symlinks=False)]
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


def _first_open(home: Path) -> datetime:
    """When this home was first opened by this code: the first open records it, beside ``work`` so a restore of
    ``work`` keeps it. A record that cannot be written refuses the open: a station made meanwhile would count as made
    before the upgrade once one is. A record that cannot be read counts as the earliest time: no station owns a folder
    by name alone, the side that never hands one workspace's device to another. A home with no hard links gets the
    record by an exclusive create instead: still only the first caller's, though one read meanwhile, or a crash part
    way, sees it empty, so the earliest time."""
    f = home / FIRST_OPEN
    if not f.exists():
        tmp = home / f"{FIRST_OPEN}.{os.getpid()}.{threading.get_ident()}"
        try:
            home.mkdir(parents=True, exist_ok=True)
            stamp = now().isoformat().encode()
            with open(tmp, "wb") as out:
                out.write(stamp)
                out.flush()
                os.fsync(out.fileno())
            try:
                os.link(tmp, f)  # whole, and only the first caller's
            except FileExistsError:
                pass
            except OSError as e:
                if e.errno not in NO_LINKS:
                    raise
                _create_once(f, stamp)
        except OSError as e:
            raise OSError(e.errno, f"cannot record this home's first open in {f}: {e.strerror or e}") from e
        finally:
            tmp.unlink(missing_ok=True)
    try:
        when = datetime.fromisoformat(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        when = None
    return when if when is not None and when.tzinfo is not None else datetime.min.replace(tzinfo=timezone.utc)


def _create_once(f: Path, data: bytes) -> None:
    """Write ``f`` unless it exists: the first caller's ``data``, a later caller's never."""
    try:
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def _kept_name(name: str) -> str:
    """``name`` as one folder name: ``/`` written ``%2F``, and one too long for a file name cut, with a hash."""
    flat = name.replace("%", "%25").replace("/", "%2F")
    if len(flat.encode()) <= KEPT_MAX:
        return flat
    head = flat.encode()[:KEPT_MAX - 17].decode(errors="ignore")
    return f"{head}~{hashlib.sha256(name.encode()).hexdigest()[:16]}"


def _owners(meta: Any, old: Path, name: str, before: datetime) -> list[tuple[str, str]]:
    """(workspace id, station id) of every approved calibration ``old`` holds and of every station named ``name`` made
    before ``before``, in any workspace."""
    from rplat.store.scope import ScopedStore

    cal = old / "calibration"
    held = [(ws.name, sta.name) for ws in sorted(_dirs(cal)) if is_id(ws.name, "ws")
            for sta in sorted(_dirs(ws)) if is_id(sta.name, "sta")]
    store = meta.store if isinstance(meta, ScopedStore) else meta  # owners in every workspace, not one
    named = [(s.workspace_id, s.id) for s in store.find(Station, name=name) if s.created_at < before]
    return sorted(set(held) | set(named))


def move_name_keyed(home: str | Path, meta: Any) -> list[str]:
    """Move every folder under ``home``'s ``work/stations`` still keyed by station name to its owners (see the
    module); ``meta`` is the store that holds its stations. Safe to run from several processes at once: the move runs
    under a lock, and a folder moved already is gone. Returns the names moved."""
    work = Path(home) / "work"
    root = work / ROOT
    before = _first_open(Path(home))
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
            for ws, sta in _owners(meta, old, name, before):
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
            flat = _kept_name(name)  # one folder per name, never inside another name's
            kept = work / KEPT / flat
            n = 1
            while kept.exists():
                n += 1
                kept = work / KEPT / f"{flat}.{n}"
            kept.mkdir(parents=True)
            (kept / ".name").write_text(name, encoding="utf-8")  # the whole name, for whoever recovers it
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
