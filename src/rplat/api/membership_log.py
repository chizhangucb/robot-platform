"""One version per workspace that every change of who may do what commits through (ADR 0012, ADR 0013).

The meta slot writes one record at a time, and a change of access writes several (members, roles, events). So
changes do not write directly. Each one commits a plan to a per-workspace log, and the plan is applied after:

- The ``Workspace`` record's row version is the workspace's membership version ``v``, and its
  ``membership_entry`` names the committed entry not applied yet (None when everything is applied).
- A change settles the workspace (below), reads at ``v``, and plans its writes. It writes the plan as an ``Event``
  under a fresh random id, then commits with ``put_expecting`` on the ``Workspace`` record, setting
  ``membership_entry`` to that id. That is a true compare-and-set: exactly one change wins ``v``; the others get
  ``StaleVersion``, start again from their reads, and their entries are never applied.
- Settling: whoever finds ``membership_entry`` set (a reader or a writer, in any process) applies that entry, then
  sets the field back to None with ``put_expecting``. A winner that dies before applying is finished by the next
  caller, and nothing treats a half-applied change as settled. Each change moves the version twice.
- Applying is idempotent. An update names the version its record was read at and lands only on that version (a
  later version means it was applied already, since only log entries change these records). New members and roles
  are written inert by the committer before it commits and turned on by such an update (see ``Plan``); only
  records nothing changes later (start tokens, events) are created at apply time. Nothing here rests on
  ``created_at``.
"""
from __future__ import annotations

import logging
from typing import Any

LOG_TYPE = "membership_change"
MAX_SETTLE_STEPS = 10_000
log = logging.getLogger("rplat.api")


def after(version: int) -> int:
    """The settled version right after the change committed at ``version`` (commit, then clear)."""
    return version + 2


def _jsonable(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


class Plan:
    """The writes of one change, applied after it commits. Built while the change reads; nothing is written yet.

    New members and roles are written by the change itself just before it commits (``pre``), in a form that
    grants nothing: a member with no login subject, a role held by such a member. Applying turns them on with an
    update guarded by row version, like any other update, so no applier ever creates a record that a later change
    may have changed since. Only records nothing changes after their creation (start tokens, events) are created
    when the plan is applied, where a late duplicate writes the same content.
    """

    def __init__(self, op: str):
        self.op = op
        self.pre: list[Any] = []  # records the committer writes before its commit; inert until applied
        self.writes: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self._holder: Any = None

    def create(self, record: Any) -> Any:
        """A new record, live once the plan is applied. Returns it as it will be (its id is fixed now)."""
        from rplat.schema import Member, Role

        if isinstance(record, Member) and record.login_subject is not None:
            self.pre.append(record.model_copy(update={"login_subject": None}))
            self._turn_on(record, login_subject=record.login_subject)
        elif isinstance(record, Role):
            if any(isinstance(r, Member) and r.id == record.member_id for r in self.pre):
                self.pre.append(record)  # held by a member made inert above: on when that member is
            else:
                self.pre.append(record.model_copy(update={"member_id": self._inert_holder(record).id}))
                self._turn_on(record, member_id=record.member_id)
        else:
            body = record.model_dump(mode="json")
            body.pop("created_at", None)
            self.writes.append({"kind": record.record_kind(), "id": record.id, "base": None, "record": body})
        return record

    def _inert_holder(self, role: Any) -> Any:
        """A member that is never live, to hold new roles for existing members until the plan is applied."""
        from rplat.schema import Member

        if self._holder is None:
            self._holder = Member(workspace_id=role.workspace_id, kind="person", display_name="pending grant")
            self.pre.append(self._holder)
        return self._holder

    def _turn_on(self, record: Any, **fields: Any) -> None:
        self.writes.append({"kind": record.record_kind(), "id": record.id, "base": "pre",
                            "set": {k: _jsonable(v) for k, v in fields.items()}})

    def set(self, record: Any, version: int, **fields: Any) -> None:
        """Change ``fields`` of ``record``, read at row ``version``. Two changes to one record merge."""
        fields = {k: _jsonable(v) for k, v in fields.items()}
        for w in self.writes:
            if w["kind"] == record.record_kind() and w["id"] == record.id:
                (w["record"] if w["base"] is None else w["set"]).update(fields)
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
            if ws.membership_entry is None:
                return v
            entry = self.meta.get(Event, ws.membership_entry)  # written before the pointer, so it is there
            self._apply(workspace_id, entry)
            self._mark(entry, applied=v)
            try:
                self.meta.put_expecting(ws.model_copy(update={"membership_entry": None}), v)
            except StaleVersion:
                pass  # another caller cleared it first
        raise RuntimeError(f"workspace {workspace_id}: membership log did not settle")

    def settled(self, workspace_id: str, version: int) -> bool:
        """Whether ``version`` is still the workspace's version, with nothing committed on top of it."""
        from rplat.schema import Workspace

        ws, v = self.meta.get_versioned(Workspace, workspace_id)
        return v == version and ws.membership_entry is None

    def commit(self, workspace_id: str, version: int, plan: Plan) -> bool:
        """Commit ``plan`` as the change at ``version``. False when another change took that version first."""
        from rplat.schema import Event, Workspace
        from rplat.schema.ids import new_id
        from rplat.store.integrity import StaleVersion

        ws, v = self.meta.get_versioned(Workspace, workspace_id)
        if v != version or ws.membership_entry is not None:
            return False
        kinds = _kinds()
        for record in plan.pre:  # fresh ids only this change writes: inert until the plan is applied
            self.meta.put(record)
        for w in plan.writes:
            if w["base"] == "pre":
                w["base"] = self.meta.get_versioned(kinds[w["kind"]], w["id"])[1]
        entry = self.meta.put(Event(id=new_id("ev"), workspace_id=workspace_id, type=LOG_TYPE,
                                    data={"version": version, "op": plan.op, "writes": plan.writes,
                                          "events": plan.events}))
        try:
            self.meta.put_expecting(ws.model_copy(update={"membership_entry": entry.id}), version)
        except StaleVersion:
            self._mark(entry, lost=True)
            return False
        return True

    def _mark(self, entry: Any, **flags: Any) -> None:
        """Note on an entry what became of it (audit only: nothing reads these to decide anything)."""
        from rplat.schema import Event

        try:
            self.meta.update(Event, entry.id, data={**entry.data, **flags})
        except Exception:  # noqa: BLE001 (best effort: the pointer, not this note, decides what is applied)
            log.warning("could not mark membership log entry %s", entry.id, exc_info=True)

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
