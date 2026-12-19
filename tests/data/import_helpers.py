"""Builders for the import tests: a small LeRobot dataset on disk, edited to be bad in one named way."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
from rplat.adapters.data_source._lerobot_fixture import write_dataset
from rplat.adapters.data_source.lerobot_import import LeRobotImport
from rplat.data.index import Index
from rplat.data.source_ingest import Target, index_and_gate_all, write_sessions
from rplat.schema import new_id

__all__ = ["write_dataset", "edit_rows", "edit_info", "do_import", "frames_of", "rights_people"]


def edit_rows(root: Path, fn: Callable[[dict[str, list]], None], file: int = 0) -> None:
    """Rewrite one data parquet after ``fn`` changed its columns (a dict of python lists)."""
    path = sorted((root / "data").rglob("*.parquet"))[file]
    cols = pq.read_table(path).to_pydict()
    fn(cols)
    pq.write_table(pa.table(cols), path)


def edit_info(root: Path, fn: Callable[[dict], None]) -> None:
    p = root / "meta" / "info.json"
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d))


def do_import(root: Path, home: Path, *, group: str = "episode", skip_bad: bool = False, **kw):
    """The import the command does, without the command: source, sessions, index, gate. Returns the source, the
    index and each session's gate result."""
    src = LeRobotImport(root, skip_bad=skip_bad, **kw)
    target = Target(new_id("ws"), new_id("sta"), new_id("snap"), "cd" * 32, home / "sessions")
    written = write_sessions(src.episodes(10**6), target, src.provenance(), nominal_hz=src.fps, group=group)
    idx = Index(home / "index")
    return src, idx, index_and_gate_all(written, idx)


def frames_of(path: Path, role: str = "follower"):
    from rplat.data.session import SessionReader

    return list(SessionReader(path).frames(role))


def rights_people(tmp_path: Path, admin_email: str = "alice@example.com") -> SimpleNamespace:
    """A workspace made through A13: an Admin (alice, who signed in), an Engineer (bob), an agent and a removed
    Admin (carol). Returns the meta store, the workspace id and each member id."""
    from rplat.adapters.login.fake import FakeLogin
    from rplat.api.auth import Access
    from rplat.platform import Platform

    plat = Platform.ephemeral(tmp_path)  # the store of the home whose index is <tmp_path>/index (R2 round 1)
    login = FakeLogin()
    access = Access(plat.meta, login)

    def sign_in(email: str) -> str:
        return login.complete_email_link(login.start_email_link(email), login.inbox(email)).token

    alice = sign_in(admin_email)
    ws = next(w["workspace_id"] for w in access.me(alice)["workspaces"] if w["home"])
    admin = next(m["member_id"] for m in access.list_members(alice, ws) if m["display_name"] == admin_email)
    engineer = access.add_member(alice, ws, email="bob@example.com", roles=["engineer"])["member_id"]
    agent = access.add_agent(alice, ws, display_name="bot", roles=["engineer"])["member_id"]
    removed = access.add_member(alice, ws, email="carol@example.com", roles=["admin"])["member_id"]
    access.remove_member(alice, ws, removed)
    return SimpleNamespace(meta=plat.meta, ws=ws, admin=admin, engineer=engineer, agent=agent, removed=removed)
