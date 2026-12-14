"""One version per workspace that every change of who may do what commits through (ADR 0012).

The meta slot writes one record at a time, and a change of access writes several (members, roles, events). So
changes do not write directly. Each one commits a plan to a per-workspace log, and the plan is applied after:

- The ``Workspace`` record's row version is the workspace's membership version ``v``. Nothing else rewrites that
  record (the schema has no field to change on it after creation).
- A change settles the workspace (below), reads at ``v``, plans its writes, and commits by creating the log entry
  for ``v``: an ``Event`` whose id is derived from the workspace and ``v``. Creating it is exclusive. Every meta
  adapter refuses a put that would change a stored record's ``created_at``, so the first commit for ``v`` wins and
  every other one starts again from its reads. Two changes in one workspace therefore never interleave: the one
  that commits second read after the first was applied.
- Settling: whoever finds an entry for the current ``v`` (a reader or a writer, in any process) applies it, then
  moves ``v`` on with ``put_expecting`` on the ``Workspace`` record. A change interrupted half way is finished by
  the next caller, and nothing treats a half-applied change as settled.
- Applying is idempotent. An update names the version its record was read at and lands only on that version (a
  later version means it was applied already, since only log entries change these records). A create lands only
  where nothing is stored, with the applier's own ``created_at``, so a late applier cannot overwrite it.
"""
from __future__ import annotations

import secrets
from typing import Any

LOG_TYPE = "membership_change"
MAX_SETTLE_STEPS = 10_000


def log_id(workspace_id: str, version: int) -> str:
    from rplat.schema.ids import derived_id

    return derived_id("ev", "membership-log", workspace_id, str(version))


def _jsonable(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


class Plan:
    """The writes of one change, applied after it commits. Built while the change reads; nothing is written yet."""

    def __init__(self, op: str):
        self.op = op
        self.writes: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def create(self, record: Any) -> Any:
        """A new record, stored when the plan is applied. Returns it (its id is fixed now)."""
        body = record.model_dump(mode="json")
        body.pop("created_at", None)
        self.writes.append({"kind": record.record_kind(), "id": record.id, "base": None, "record": body})
        return record

    def set(self, record: Any, version: int, **fields: Any) -> None:
        """Change ``fields`` of ``record``, read at row ``version``. Two changes to one record merge."""
        fields = {k: _jsonable(v) for k, v in fields.items()}
        for w in self.writes:
            if w["kind"] == record.record_kind() and w["id"] == record.id:
                if w["base"] is None:
                    w["record"].update(fields)
                else:
                    w["set"].update(fields)
                return
        self.writes.append({"kind": record.record_kind(), "id": record.id, "base": version, "set": fields})

    def event(self, type: str, station_id: str | None = None, **data: Any) -> None:
        from rplat.schema.ids import new_id

        self.events.append({"id": new_id("ev"), "type": type, "station_id": station_id,
                            "data": {k: _jsonable(v) for k, v in data.items()}})


def _kinds() -> dict[str, type]:
    from rplat.schema import Event, Member, Role, StartToken

    return {c.record_kind(): c for c in (Member, Role, StartToken, Event)}


class WorkspaceLog:
    """The membership log of every workspace in one meta store. Stateless: any number of these, in any number of
    processes, agree through the store alone."""

    def __init__(self, meta: Any):
        self.meta = meta

    def head(self, workspace_id: str) -> int:
        """The workspace's settled version: every committed change applied. ``KeyError`` for no such workspace."""
        from rplat.schema import Event, Workspace
        from rplat.store.integrity import StaleVersion

        for _ in range(MAX_SETTLE_STEPS):
            ws, v = self.meta.get_versioned(Workspace, workspace_id)
            entry = self.meta.try_get(Event, log_id(workspace_id, v))
            if entry is None:
                return v
            self._apply(workspace_id, entry)
            try:
                self.meta.put_expecting(ws, v)
            except StaleVersion:
                pass  # another caller moved it on first
        raise RuntimeError(f"workspace {workspace_id}: membership log did not settle")

    def settled(self, workspace_id: str, version: int) -> bool:
        """Whether ``version`` is still the workspace's version, with nothing committed on top of it."""
        from rplat.schema import Event, Workspace

        _, v = self.meta.get_versioned(Workspace, workspace_id)
        return v == version and self.meta.try_get(Event, log_id(workspace_id, version)) is None

    def commit(self, workspace_id: str, version: int, plan: Plan) -> bool:
        """Commit ``plan`` as the change at ``version``. False when another change took that version first."""
        from rplat.schema import Event

        nonce = secrets.token_hex(8)
        entry = Event(id=log_id(workspace_id, version), workspace_id=workspace_id, type=LOG_TYPE,
                      data={"version": version, "nonce": nonce, "op": plan.op, "writes": plan.writes,
                            "events": plan.events})
        try:
            self.meta.put(entry)
        except ValueError:
            return False  # stored already, by the change that won this version
        got = self.meta.try_get(Event, entry.id)
        return got is not None and got.data.get("nonce") == nonce

    def _apply(self, workspace_id: str, entry: Any) -> None:
        from rplat.schema import Event
        from rplat.store.integrity import StaleVersion

        kinds = _kinds()
        for w in entry.data.get("writes", ()):
            cls = kinds[w["kind"]]
            if w["base"] is None:
                self._create(cls, {**w["record"], "workspace_id": workspace_id})
                continue
            try:
                cur, ver = self.meta.get_versioned(cls, w["id"])
            except KeyError:
                continue
            if ver != w["base"]:
                continue  # applied already (only log entries change these records)
            new = cls.model_validate({**cur.model_dump(), **w["set"]})
            try:
                self.meta.put_expecting(new, ver)
            except StaleVersion:
                pass  # another applier landed it
        for e in entry.data.get("events", ()):
            self._create(Event, {"id": e["id"], "workspace_id": workspace_id, "type": e["type"],
                                 "station_id": e.get("station_id"), "data": e["data"]})

    def _create(self, cls: type, body: dict[str, Any]) -> None:
        if self.meta.try_get(cls, body["id"]) is not None:
            return
        try:
            self.meta.put(cls.model_validate(body))
        except ValueError:
            if self.meta.try_get(cls, body["id"]) is None:
                raise
