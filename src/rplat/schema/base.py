"""Base classes: every record belongs to exactly one workspace and is refused without one.

Nothing is changed in place. Lists are tuples and mappings are read-only, so a change goes through assignment
(validated) or a new record. Write-once records and value parts refuse assignment too. NaN and infinity are
refused everywhere: JSON has no way to write them, so they would come back as null.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Annotated, Any, ClassVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    model_validator,
)

from rplat.schema.ids import ID_PATTERN, PREFIXES, id_pattern, new_id


def now() -> datetime:
    return datetime.now(timezone.utc)


def Ref(prefix: str):  # noqa: N802 (reads as a type)
    """A string that must be an id of the type with ``prefix``."""
    if prefix not in PREFIXES.values():
        raise ValueError(f"unknown id prefix {prefix!r}")
    return Annotated[str, StringConstraints(pattern=id_pattern(prefix))]


def _freeze(v: Any) -> Any:
    if isinstance(v, Mapping):
        return MappingProxyType({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError("NaN and infinity are not allowed: JSON cannot hold them")
    return v


def _thaw(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {k: _thaw(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_thaw(x) for x in v]
    return v


def FrozenMap(value: Any = Any):  # noqa: N802 (reads as a type)
    """A read-only ``dict[str, value]``, deep: nested lists become tuples and nested dicts read-only."""
    return Annotated[dict[str, value], AfterValidator(_freeze), PlainSerializer(_thaw)]


AnyId = Annotated[str, StringConstraints(pattern=ID_PATTERN)]
WorkspaceId = Ref("ws")
Name = Annotated[str, StringConstraints(min_length=1)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Key = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.-]*$")]  # stable family key of a versioned record
DeviceRole = Annotated[str, StringConstraints(pattern=r"^[^/\s]+$")]  # ADR 0008 joins names as <role>/<name>
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
TimeNs = Annotated[int, Field(ge=0)]  # nanoseconds since the Unix epoch on the station clock (ADR 0007)
Version = Annotated[int, Field(ge=1)]

_CONFIG = dict(extra="forbid", validate_assignment=True, validate_default=True, allow_inf_nan=False)


class Model(BaseModel):
    """A value inside a record. No id, no workspace of its own, never changes."""

    model_config = ConfigDict(**_CONFIG, frozen=True)


class Scoped(BaseModel):
    """Anything stored on its own. Carries its workspace, which every access check reads."""

    model_config = ConfigDict(**_CONFIG)
    KIND: ClassVar[str] = ""
    workspace_id: WorkspaceId

    @classmethod
    def record_kind(cls) -> str:
        return cls.KIND

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False):
        """A copy; with ``update`` the result is validated like a new record."""
        if not update:
            return super().model_copy(deep=deep)
        return type(self).model_validate({**self.model_dump(), **update})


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
    """A record that never changes once written. A change makes a new record with a new id."""

    model_config = ConfigDict(frozen=True)

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False):
        if update:
            raise TypeError(f"{self.KIND} is write-once: make a new record instead of updating {self.id}")
        return super().model_copy(deep=deep)
