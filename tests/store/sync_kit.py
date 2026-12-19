"""A station and a server for the sync tests, with a network between them that a test can cut.

The server is a real SQLite meta store and a real local blob folder, built through ``Platform`` (so its blobs sit
behind the storage cap), wrapped so every call fails with ``ConnectionError`` while the network is cut, the quota
ledger included.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from rplat.adapters.blob.local import LocalBlobStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.config import Config
from rplat.platform import Platform
from rplat.schema import ALL_RECORDS
from rplat.station import snapshot as snap
from rplat.station.buffer import Outbox, outbox_path
from rplat.station.discovery import SimWiring
from rplat.station.loop import run_sim_session
from rplat.store.quota import SYSTEM_WORKSPACE_ID
from rplat.store.sync import Syncer, key_problem, local_only, session_keys

SERVER = "srv_test"


class Net:
    def __init__(self) -> None:
        self.up = True
        self.ledger_up = True
        self.calls = 0

    def check(self, ledger: bool = False) -> None:
        self.calls += 1
        if not self.up or (ledger and not self.ledger_up):
            raise ConnectionError("server unreachable (network cut)")


class CutLedger:
    def __init__(self, inner: Any, net: Net):
        self._inner, self._net = inner, net

    def __getattr__(self, name: str) -> Any:
        fn = getattr(self._inner, name)

        def call(*a: Any, **kw: Any) -> Any:
            self._net.check(ledger=True)
            return fn(*a, **kw)

        return call


class CutMeta(SQLiteStore):
    def __init__(self, path: str, net: Net):
        super().__init__(path)
        self.net = net

    def _c(self) -> None:
        self.net.check()

    def put(self, record):
        self._c()
        return super().put(record)

    def get(self, cls, id):
        self._c()
        return super().get(cls, id)

    def find(self, cls, **where):
        self._c()
        return super().find(cls, **where)

    def update(self, cls, id, **fields):
        self._c()
        return super().update(cls, id, **fields)

    def get_versioned(self, cls, id):
        self._c()
        return super().get_versioned(cls, id)

    def put_expecting(self, record, version):
        self._c()
        return super().put_expecting(record, version)

    def put_if_unmoved(self, record, expect):
        self._c()
        return super().put_if_unmoved(record, expect)

    def usage_ledger(self, store):
        return CutLedger(super().usage_ledger(store), self.net)


class CutBlob(LocalBlobStore):
    def __init__(self, root: str, net: Net):
        super().__init__(root)
        self.net = net

    def put(self, key, data):
        self.net.check()
        return super().put(key, data)

    def get(self, key):
        self.net.check()
        return super().get(key)

    def exists(self, key):
        self.net.check()
        return super().exists(key)

    def list(self, prefix=""):
        self.net.check()
        return super().list(prefix)

    def sizes(self, prefix=""):
        self.net.check()
        return super().sizes(prefix)

    def delete(self, key):
        self.net.check()
        return super().delete(key)


def server_platform(root: Path, net: Net, cap: int | None = None) -> Platform:
    root.mkdir(parents=True, exist_ok=True)
    return Platform(
        Config(home=root, cap_bytes=cap),
        meta=CutMeta(str(root / "meta.db"), net),
        blob=CutBlob(str(root / "blobs"), net),
    )


class Rig:
    """One station home and one server, with the network between them."""

    def __init__(self, tmp: Path, cap: int | None = None):
        self.tmp = tmp
        self.station = Platform.ephemeral(tmp / "station")
        self.net = Net()
        self.cap = cap
        self.server = server_platform(tmp / "server", self.net, cap)
        self.outbox = Outbox(outbox_path(self.station.home))
        self.syncer = self.make_syncer()

    def make_syncer(self) -> Syncer:
        def connect():
            self.net.check()
            return self.server

        return Syncer(self.station, self.outbox, SERVER, connect)

    def recap(self, cap: int | None) -> None:
        """The server's operator changes its storage cap: a new Platform on the same stores."""
        self.cap = cap
        self.server = server_platform(self.tmp / "server", self.net, cap)
        self.syncer = self.make_syncer()

    def run(self, episodes: int = 2, **kw: Any) -> Any:
        kw = {"episode_s": 0.5, "sim_time": True, "threaded": False, "policy_name": "scripted", **kw}
        return run_sim_session(
            self.station,
            SimWiring(control_hz=50.0),
            episodes=episodes,
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            allow_fakes=True,
            **kw,
        )


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def station_view(station: Platform) -> tuple[dict[str, Any], dict[str, str]]:
    """What the station sends: its records by (kind, id) and its files by key -> sha256."""
    recs, files, owner, stations = {}, {}, {}, set()
    for cls in ALL_RECORDS:
        for r in station.meta.find(cls):
            if local_only(r) is None:
                recs[(r.record_kind(), r.id)] = r
                if r.record_kind() == "session":
                    for k in session_keys(r):
                        owner[k] = r
                        if not station.blob.exists(k):
                            files[k] = sha((Path(station.home) / k).read_bytes())
                elif r.record_kind() == "station":
                    stations.add(r.id)
    for k in station.blob.list():
        files[k] = sha(station.blob.get(k))
    # a key another station could hold stays on the station (``key_problem``)
    return recs, {k: d for k, d in files.items() if key_problem(k, d, owner, stations) is None}


def server_view(server: Platform) -> tuple[dict[str, Any], dict[str, str]]:
    recs = {
        (r.record_kind(), r.id): r
        for cls in ALL_RECORDS
        for r in server.meta.find(cls)
        if r.workspace_id != SYSTEM_WORKSPACE_ID
    }  # the server's own storage alerts are not the station's
    files = {k: sha(server.blob.get(k)) for k in server.blob.list()}
    return recs, files


def assert_same(station: Platform, server: Platform) -> None:
    s_recs, s_files = station_view(station)
    v_recs, v_files = server_view(server)
    assert set(v_recs) == set(s_recs), sorted(set(s_recs) ^ set(v_recs))
    for k, r in s_recs.items():
        assert v_recs[k] == r, k
    assert v_files == s_files


def station_copies(rig, path, key):
    """Every copy of a session's bytes on the station: its working file, and (since S3, CHI-980) the copy the run
    put in the station's blob store under the same key."""
    out = [Path(path)]
    if rig.station.blob.exists(key):
        out.append(Path(rig.station.blob.path(key)))
    return out


def lose_station_copies(rig, path, key):
    """The station no longer holds the session's bytes anywhere."""
    for p in station_copies(rig, path, key):
        os.chmod(p, 0o644)
        os.unlink(p)
