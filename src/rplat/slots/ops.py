"""Operations slots: line I/O (PLC and MES signals) and login (who is calling)."""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any

from rplat.slots.base import Adapter, motor_write

SIGNAL_DIRECTIONS = ("in", "out")  # in: the line sets it, we read it; out: we set it
SIGNAL_TYPES = {"bool": bool, "int": int, "float": float}


@dataclass(frozen=True)
class SignalSpec:
    name: str  # part_present, cycle_start, done, fault
    direction: str
    type: str

    def __post_init__(self) -> None:
        if self.direction not in SIGNAL_DIRECTIONS:
            raise ValueError(f"signal {self.name!r}: direction must be one of {SIGNAL_DIRECTIONS}")
        if self.type not in SIGNAL_TYPES:
            raise ValueError(f"signal {self.name!r}: type must be one of {sorted(SIGNAL_TYPES)}")


class LineIO(Adapter, abc.ABC):
    """PLC and MES signals: part present, cycle start, done, fault.

    Outputs drive conveyors, clamps and grippers, so ``write_output`` is a motor write: only System 0 calls it,
    and a registered line I/O adapter is a fake or names its hardware in ``REQUIRES``. Motor writes go only through the methods marked ``@motor_write``; no other method may move or power a motor.
    """

    KNOWN_CAPABILITIES = frozenset({"inject"})
    CAPABILITY_METHODS = {"inject": ("inject",)}

    @abc.abstractmethod
    def connect(self) -> None: ...
    @abc.abstractmethod
    def disconnect(self) -> None: ...
    @abc.abstractmethod
    def signals(self) -> tuple[SignalSpec, ...]: ...
    @abc.abstractmethod
    def read(self, signal: str) -> Any:
        """Unknown signal: KeyError."""
    @abc.abstractmethod
    @motor_write
    def write_output(self, signal: str, value: Any) -> None:
        """Outputs only: writing an input is PermissionError, a wrong type TypeError, an unknown name KeyError."""
    def inject(self, signal: str, value: Any) -> None:
        """Set an input as the line would (sim and tests). Capability ``inject``."""
        raise self._unsupported("inject")


@dataclass(frozen=True)
class Identity:
    subject: str  # stable id at the login provider
    kind: str  # person or agent
    email: str | None = None


@dataclass(frozen=True)
class LoginSession:
    token: str
    identity: Identity
    expires_at_ns: int


class Login(Adapter, abc.ABC):
    """Who is calling. Anything not provably valid is refused with AuthError: no token, a bad one, an expired
    or revoked one, a used or wrong link code."""

    KNOWN_CAPABILITIES = frozenset({"email_link", "agent_keys", "google"})
    FLAG_ONLY_CAPABILITIES = frozenset({"google"})
    CAPABILITY_METHODS = {"email_link": ("start_email_link", "complete_email_link"),
                          "agent_keys": ("issue_agent_key",)}

    @abc.abstractmethod
    def verify(self, token: str) -> Identity: ...
    @abc.abstractmethod
    def revoke(self, token: str) -> None: ...
    def start_email_link(self, email: str) -> str:
        """Send a sign-in link; returns the challenge id. Capability ``email_link``."""
        raise self._unsupported("email_link")
    def complete_email_link(self, challenge: str, code: str) -> LoginSession:
        """Trade the code from the link for a session, once. Capability ``email_link``."""
        raise self._unsupported("email_link")
    def issue_agent_key(self, subject: str) -> str:
        """A key an agent uses as its token. Capability ``agent_keys``."""
        raise self._unsupported("agent_keys")
