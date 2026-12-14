"""Base classes: every record belongs to exactly one workspace and is refused without one."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from rplat.schema.ids import ID_PATTERN, PREFIXES, id_pattern, new_id


def now() -> datetime:
    return datetime.now(timezone.utc)


def Ref(prefix: str):  # noqa: N802 (reads as a type)
    """A string that must be an id of the type with ``prefix``."""
    if prefix not in PREFIXES.values():
        raise ValueError(f"unknown id prefix {prefix!r}")
    return Annotated[str, StringConstraints(pattern=id_pattern(prefix))]


AnyId = Annotated[str, StringConstraints(pattern=ID_PATTERN)]
WorkspaceId = Ref("ws")
Name = Annotated[str, StringConstraints(min_length=1)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
TimeNs = Annotated[int, Field(ge=0)]  # nanoseconds since the Unix epoch on the station clock (ADR 0007)


class Model(BaseModel):
    """A part of a record. No id, no workspace of its own."""

    model_config = ConfigDict(extra="forbid")


class Scoped(Model):
    """Anything stored on its own. Carries its workspace, which every access check reads."""

    KIND: ClassVar[str] = ""
    workspace_id: WorkspaceId

    @classmethod
    def record_kind(cls) -> str:
        return cls.KIND


class Record(Scoped):
    """A stored record with its own id (ADR 0009). ``KIND`` names it; its prefix comes from ``PREFIXES``."""

    PREFIX: ClassVar[str] = ""
    id: AnyId
    created_at: datetime = Field(default_factory=now)

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        if cls.__dict__.get("KIND"):
            cls.PREFIX = PREFIXES[cls.KIND]

    @model_validator(mode="before")
    @classmethod
    def _fill_id(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("id") is None and cls.PREFIX:
            data = {**data, "id": new_id(cls.PREFIX)}
        return data

    @model_validator(mode="after")
    def _id_matches_kind(self) -> "Record":
        if not self.id.startswith(self.PREFIX + "_"):
            raise ValueError(f"{self.KIND} id must start with {self.PREFIX}_, got {self.id!r}")
        return self


class WriteOnce(Record):
    """A record that never changes once written. Changing it makes a new record."""

    model_config = ConfigDict(frozen=True)
