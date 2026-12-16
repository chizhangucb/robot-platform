"""What every adapter has: a name, a slot, what it needs to run, and a capabilities manifest.

Kept light on purpose: this module and every adapter module import only the standard library at the top, so
discovering every adapter stays fast and pulls in no vendor SDK. Heavy imports go inside the method that needs them.
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Iterator, TypeVar

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")
REQUIREMENT_KINDS = ("env", "pkg", "hardware", "service")


F = TypeVar("F", bound=Callable[..., Any])
MOTOR_WRITE = "__rplat_motor_write__"


def motor_write(fn: F) -> F:
    """Marks a slot method that moves or powers a motor. Only ``rplat.safety`` (System 0) may call one.

    ``tests/rules`` fails on any reference to a marked method's name outside ``rplat.safety``. Conformance writes
    to fakes go through ``rplat.safety.conformance``.
    """
    setattr(fn, MOTOR_WRITE, True)
    return fn


def motor_write_methods(interface: type) -> tuple[str, ...]:
    """Names of the marked methods an interface defines."""
    return tuple(sorted(n for n, f in vars(interface).items() if getattr(f, MOTOR_WRITE, False)))


class FakeDeviceRefused(RuntimeError):
    """A class states ``FAKE = True`` but runs a hardware adapter's code on something that is not that adapter's
    known fake backend. Never read as "real" and never as "fake": refused, naming what it runs on."""


#: exact fake class -> its check: ``check(device)`` is "" when the device runs on its fake backend right now, else
#: why not. Filled by ``fake_backend`` at import of the adapter module; a class is never matched by inheritance
_FAKE_BACKENDS: dict[type, Callable[[Any], str]] = {}


def fake_backend(check: Callable[[Any], str]) -> Callable[[type], type]:
    """Class decorator: names ``check`` as the live backend check of the fake class it decorates (one that runs a
    hardware adapter's code over an in-memory backend). Put it under ``@register``, so the class has its check
    before it is registered. ``check(device)`` is "" when the device runs on its fake backend right now, else why
    not."""
    def deco(cls: type) -> type:
        if not isinstance(cls, type) or cls.__dict__.get("FAKE") is not True or cls in _FAKE_BACKENDS:
            raise ValueError(f"{getattr(cls, '__qualname__', cls)!r} is not a fake class, or already has a backend "
                             "check")
        _FAKE_BACKENDS[cls] = check
        return cls
    return deco


def _hardware_lineage(cls: type) -> list[str]:
    """The ``hardware:`` requirements any class ``cls`` derives from states for itself (its own ``REQUIRES``)."""
    out = []
    for k in cls.__mro__:
        reqs = k.__dict__.get("REQUIRES", ())
        if isinstance(reqs, (list, tuple)):
            out += [r for r in reqs if isinstance(r, str) and r.startswith("hardware:")]
    return out


def is_fake(obj: Any) -> bool:
    """Is this a fake? ``obj`` is a class or a device (an adapter instance).

    A class is a fake only when it says ``FAKE = True`` itself. Never inherited: a real adapter that reuses a fake's
    code by subclassing it is not a fake, so it cannot skip the ``hardware:`` rule or be moved by tests.

    A class that says ``FAKE`` and runs a hardware adapter's code (any class it derives from requires
    ``hardware:...``) is a fake only if it is that adapter's own fake class, decorated with ``fake_backend``; any other
    (``class Liar(SO101Robot): FAKE = True``, or ``FAKE`` set on the real class) raises ``FakeDeviceRefused``.

    A device is a fake only when its class is, and, for a hardware adapter's fake, when its backend is the known
    fake type right now (``fake_backend``): asked at every call, never remembered, so a backend swapped after the
    device was built, or a ``__class__`` reassigned, is caught where it is asked. A fake class on anything else
    raises ``FakeDeviceRefused``. Ask it with the device wherever a device is at hand (System 0 does)."""
    cls = obj if isinstance(obj, type) else type(obj)
    if cls.__dict__.get("FAKE") is not True:
        return False
    hw = _hardware_lineage(cls)
    if not hw:
        return True
    check = _FAKE_BACKENDS.get(cls)
    if check is None:
        raise FakeDeviceRefused(f"{cls.__qualname__} states FAKE but runs hardware adapter code ({', '.join(hw)}) "
                                "and is not that adapter's own fake: refused, neither fake nor real")
    if obj is cls:
        return True
    try:
        why = check(obj)
    except Exception as e:  # noqa: BLE001 (a check that cannot tell is a refusal, never a pass)
        why = f"its backend check failed: {type(e).__name__}: {e}"
    if why != "":
        why = why if isinstance(why, str) and why else f"its backend check gave {why!r}, not a pass"
        raise FakeDeviceRefused(f"{cls.__qualname__} states FAKE but {why}: refused, neither fake nor real")
    return True


class Unsupported(NotImplementedError):
    """The adapter did not declare the capability this call needs."""


class AuthError(PermissionError):
    """A login, token or key was refused."""


class LoginUnavailable(RuntimeError):
    """The login service could not be asked (network, a 5xx, its own rate limit, an answer that does not parse).
    Never a pass and never an ``AuthError``: the caller is refused and told to try later. ``rate_limited`` is True
    when the service said too many requests (HTTP 429), such as Supabase's cap on sign-in mails."""

    def __init__(self, message: str, *, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited


@dataclass(frozen=True)
class Manifest:
    """An adapter's own statement of what it supports (glossary: capabilities manifest)."""

    slot: str
    name: str
    capabilities: frozenset[str]
    flag_only: frozenset[str]  # declared capabilities with no conformance section
    requires: tuple[str, ...]
    fake: bool
    blocks: str  # what is blocked while it is unavailable, in user terms
    summary: str
    origin: str  # module the class lives in

    def has(self, capability: str) -> bool:
        return capability in self.capabilities

    def to_dict(self) -> dict[str, Any]:
        return {"slot": self.slot, "name": self.name, "capabilities": sorted(self.capabilities),
                "flag_only": sorted(self.flag_only), "requires": list(self.requires), "fake": self.fake, "blocks": self.blocks,
                "summary": self.summary, "origin": self.origin}


def unmet(requirement: str) -> str:
    """Why ``requirement`` is not met on this machine, or "" when it is."""
    kind, _, what = requirement.partition(":")
    if kind == "env":
        return "" if os.environ.get(what) else f"missing env {what}"
    if kind == "pkg":
        try:
            found = importlib.util.find_spec(what) is not None
        except (ImportError, ValueError):
            found = False
        return "" if found else f"missing package {what}"
    if kind == "hardware":
        return f"needs hardware {what}"
    if kind == "service":
        return f"needs running service {what}"
    return f"unknown requirement {requirement!r}"


#: manifest attributes: class-level only, so the manifest, registration and ``has`` always agree
CLASS_ONLY = frozenset({"ADAPTER_NAME", "SLOT", "CAPABILITIES", "REQUIRES", "FAKE", "BLOCKS"})


class Adapter:
    """Base of every slot interface. Adapters subclass an interface, never this class directly."""

    #: set by ``register``
    ADAPTER_NAME: ClassVar[str] = ""
    SLOT: ClassVar[str] = ""
    #: set by each slot interface: every capability word an adapter of this slot may declare
    KNOWN_CAPABILITIES: ClassVar[frozenset[str]] = frozenset()
    #: set by each slot interface: capability -> the optional methods an adapter must override to declare it
    CAPABILITY_METHODS: ClassVar[dict[str, tuple[str, ...]]] = {}
    #: set by each slot interface: capabilities that only describe the adapter (no behaviour a test can check).
    #: They have no conformance section; doctor marks them "flag only".
    FLAG_ONLY_CAPABILITIES: ClassVar[frozenset[str]] = frozenset()
    #: set by each slot interface: methods with a refusing default that every registered adapter must override
    REQUIRED_METHODS: ClassVar[tuple[str, ...]] = ()
    #: set by the adapter
    CAPABILITIES: ClassVar[frozenset[str]] = frozenset()
    #: what the adapter needs to run for real: "env:NAME", "pkg:module", "hardware:what", "service:what".
    #: Unmet, the adapter is listed as unavailable and its conformance test skips naming the need.
    REQUIRES: ClassVar[tuple[str, ...] | list[str]] = ()
    #: an in-memory stand-in for tests, never for real work. Counts only where a class states it (``is_fake``)
    FAKE: ClassVar[bool] = False
    #: what is blocked while it is unavailable, in user terms ("cloud file storage and sync")
    BLOCKS: ClassVar[str] = ""

    @classmethod
    def manifest(cls) -> Manifest:
        doc = (cls.__doc__ or "").strip().splitlines()
        caps = frozenset(cls.CAPABILITIES)
        return Manifest(slot=cls.SLOT, name=cls.ADAPTER_NAME, capabilities=caps,
                        flag_only=caps & cls.FLAG_ONLY_CAPABILITIES,
                        requires=tuple(cls.REQUIRES), fake=is_fake(cls), blocks=cls.BLOCKS,
                        summary=doc[0] if doc else "", origin=cls.__module__)

    @classmethod
    def available(cls) -> tuple[bool, str]:
        """(True, "") when every requirement is met, else (False, the first unmet one)."""
        for req in cls.REQUIRES:
            why = unmet(req)
            if why:
                return False, why
        return True, ""

    def has(self, capability: str) -> bool:
        """Reads the class, like the manifest and registration: one answer for every instance."""
        return capability in type(self).CAPABILITIES

    def __setattr__(self, name: str, value: Any) -> None:
        if name in CLASS_ONLY:
            raise AttributeError(f"{type(self).__qualname__}.{name} is part of the manifest: set it on the class, "
                                 "not on an instance")
        super().__setattr__(name, value)

    def _unsupported(self, capability: str) -> Unsupported:
        t = type(self)
        return Unsupported(f"{t.SLOT}:{t.ADAPTER_NAME} does not declare capability {capability!r}")

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["Adapter"]:
        """An instance for the slot's conformance test, cleaned up on exit.

        The default builds it with no arguments. Adapters that need a directory, a bucket prefix or a schema
        override this; anything they create for the test is removed when the block ends.
        """
        yield cls()
