"""People and access: workspace, member, role."""
from __future__ import annotations

from typing import Any

from pydantic import model_validator

from rplat.schema.base import Name, Record, Ref
from rplat.schema.vocab import MemberKind, RoleName


class Workspace(Record):
    """Owns a set of sites, stations, data and results. Belongs to itself: ``workspace_id == id``."""

    KIND = "workspace"
    name: Name
    #: the membership log entry committed at this record's current row version and not applied yet, or None
    #: when every committed change is applied (ADR 0013). Set only by ``rplat.api.membership_log``.
    membership_entry: Ref("ev") | None = None

    @model_validator(mode="before")
    @classmethod
    def _fill_id(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("id") is None and data.get("workspace_id"):
            data = {**data, "id": data["workspace_id"]}
        return data

    @model_validator(mode="after")
    def _self_owned(self) -> "Workspace":
        if self.workspace_id != self.id:
            raise ValueError("a workspace's workspace_id must be its own id")
        return self


class Member(Record):
    """A person or agent added to a workspace. What it may do comes from its ``Role`` records."""

    KIND = "member"
    kind: MemberKind
    display_name: Name
    login_subject: str | None = None  # the login slot's id for the user behind this member, or the agent key id


class Role(Record):
    """One role held by one member in one workspace. A member holds several; they add up."""

    KIND = "role"
    member_id: Ref("mem")
    name: RoleName
    station_ids: tuple[Ref("sta"), ...] = ()  # stations this grant covers, for starting sessions
    granted_by: Ref("mem")
