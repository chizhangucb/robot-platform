"""Base classes: every record belongs to exactly one workspace and is refused without one.

Nothing is changed in place. Lists are tuples and mappings are read-only, so a change goes through assignment
(validated, and undone if refused) or a new record. Write-once records and value parts refuse assignment, and
``id`` and ``workspace_id`` never change on any record. NaN and infinity are refused everywhere: JSON has no way
to write them, so they would come back as null. Every copy and every nested instance is validated again.

Python cannot stop a deliberate bypass (``model_construct``, ``object.__setattr__``, writing ``__dict__``).
Anything built that way is checked again by ``model_validate`` and by every record that holds it.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timezone
from typing import Annotated, Any, ClassVar

from pydantic import (
    AfterValidator,
    AwareDatetime,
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


def to_utc(v: datetime) -> datetime:
    """The same instant in UTC. A naive datetime is refused: it names no instant."""
    if v.tzinfo is None or v.tzinfo.utcoffset(v) is None:
        raise ValueError("a datetime needs a time zone")
    return v.astimezone(timezone.utc)


# Every datetime in the schema: time zone required, stored and compared as UTC.
UtcDatetime = Annotated[AwareDatetime, AfterValidator(to_utc)]


def Ref(prefix: str):  # noqa: N802 (reads as a type)
    """A string that must be an id of the type with ``prefix``."""
    if prefix not in PREFIXES.values():
        raise ValueError(f"unknown id prefix {prefix!r}")
    return Annotated[str, StringConstraints(pattern=id_pattern(prefix))]


class FrozenDict(Mapping):
    """A read-only mapping that pickles and copies.

    The data is an immutable tuple of ``(key, value)`` pairs, so there is no mutable dict to hand out. Every
    operator works on copies, the slot is set once and can be neither replaced nor deleted, and there is no
    ``__dict__``. Lookups scan the pairs: these maps are small settings and labels, not bulk data.
    """

    __slots__ = ("_items",)

    def __init__(self, data: Mapping[str, Any] | Iterable[tuple[str, Any]] = ()) -> None:
        try:
            object.__getattribute__(self, "_items")
        except AttributeError:
            object.__setattr__(self, "_items", tuple(dict(data).items()))
        else:
            raise TypeError("FrozenDict is read-only: it cannot be initialised again")

    def __getitem__(self, key: str) -> Any:
        for k, v in self._items:
            if k == key:
                return v
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (k for k, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: object) -> bool:
        return any(k == key for k, _ in self._items)

    def __repr__(self) -> str:
        return f"FrozenDict({dict(self._items)!r})"

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenDict is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("FrozenDict is read-only")

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return dict(self._items) == dict(other.items())
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        eq = self.__eq__(other)
        return eq if eq is NotImplemented else not eq

    __hash__ = None  # values may be unhashable; equal maps need not hash alike

    def __or__(self, other: object) -> "FrozenDict":
        if isinstance(other, Mapping):
            return FrozenDict({**dict(self._items), **dict(other.items())})
        return NotImplemented

    def __ror__(self, other: object) -> dict:
        if isinstance(other, Mapping):
            return {**dict(other.items()), **dict(self._items)}
        return NotImplemented

    def __ior__(self, other: object):
        raise TypeError("FrozenDict is read-only")

    def __reduce__(self):
        return (FrozenDict, (dict(self._items),))

    def __copy__(self) -> "FrozenDict":
        return self

    def __deepcopy__(self, memo: dict) -> "FrozenDict":
        return self  # its values are frozen too


def _freeze(v: Any) -> Any:
    """Deep-freeze a JSON value. Anything JSON cannot hold exactly is refused, so saving never fails later."""
    if type(v).__module__ == "numpy" and hasattr(v, "item"):  # numpy scalar: its plain Python value
        v = v.item()
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("NaN and infinity are not allowed: JSON cannot hold them")
        return v
    if isinstance(v, Mapping):
        if not all(isinstance(k, str) for k in v):
            raise ValueError("free-form map keys must be strings")
        return FrozenDict({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    raise ValueError(f"free-form values must be JSON (null, bool, number, string, list, map), got {type(v).__name__}")


def _thaw(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {k: _thaw(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_thaw(x) for x in v]
    return v


def FrozenMap(value: Any = Any):  # noqa: N802 (reads as a type)
    """A read-only ``dict[str, value]``, deep: nested lists become tuples and nested maps read-only."""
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

_CONFIG = dict(
    extra="forbid",
    validate_assignment=True,
    validate_default=True,
    allow_inf_nan=False,
    revalidate_instances="always",
)


class _Base(BaseModel):
    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False):
        """A copy; with ``update`` the result is validated and frozen like a new one."""
        if not update:
            return super().model_copy(deep=deep)
        frozen = [k for k in update if (f := type(self).model_fields.get(k)) is not None and f.frozen]
        if frozen:
            raise TypeError(f"{type(self).__name__}: {', '.join(frozen)} cannot change")
        return type(self).model_validate({**self.model_dump(), **update})

    def __setattr__(self, name: str, value: Any) -> None:
        # pydantic writes the field before the record-wide checks run and keeps it if they refuse; undo that.
        before, fields_set = dict(self.__dict__), set(self.__pydantic_fields_set__)
        try:
            super().__setattr__(name, value)
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(before)
            object.__setattr__(self, "__pydantic_fields_set__", fields_set)
            raise

    def __delattr__(self, name: str) -> None:
        if name in type(self).model_fields:
            raise AttributeError(f"{type(self).__name__}.{name} cannot be deleted")
        super().__delattr__(name)


class Model(_Base):
    """A value inside a record. No id, no workspace of its own, never changes."""

    model_config = ConfigDict(**_CONFIG, frozen=True)


class Scoped(_Base):
    """Anything stored on its own. Carries its workspace, which every access check reads and nothing changes."""

    model_config = ConfigDict(**_CONFIG)
    KIND: ClassVar[str] = ""
    workspace_id: Annotated[WorkspaceId, Field(frozen=True)]

    @classmethod
    def record_kind(cls) -> str:
        return cls.KIND


class Record(Scoped):
    """A stored record with its own id (ADR 0009). ``KIND`` names it; its prefix comes from ``PREFIXES``."""

    PREFIX: ClassVar[str] = ""
    id: Annotated[AnyId, Field(frozen=True)]
    created_at: Annotated[UtcDatetime, Field(default_factory=now, frozen=True)]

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
