"""The adapter registry: built-in adapters by package scan, outside adapters by entry point.

- Built in: every public module in ``rplat.adapters.<slot>`` is imported, and its ``@register`` classes land
  here. A new adapter is a new file; no shared list is edited.
- Outside packages: an entry point in group ``rplat.adapters`` named ``<slot>.<name>`` whose value is the class
  (``my_pkg.arm:MyArm``). It is registered under that slot and name.
- Registration is checked, so a manifest cannot lie: the slot exists, the class implements that slot's
  interface, every capability is a known word for the slot, and a capability is declared exactly when its
  methods are implemented. A built-in that fails a check is a bug and raises. An outside one is refused and
  listed in ``problems()``, so a broken package cannot take the platform down or replace a built-in adapter.
"""
from __future__ import annotations

import importlib
import pkgutil
from importlib import metadata
from typing import Any, Callable

from rplat.slots.base import NAME_PATTERN, REQUIREMENT_KINDS, Adapter

ENTRY_POINT_GROUP = "rplat.adapters"


class RegistryError(TypeError):
    """An adapter whose registration would make the registry lie."""


_INTERFACES: dict[str, type[Adapter]] = {}  # slot -> interface, filled by rplat.slots
_REGISTRY: dict[str, dict[str, type[Adapter]]] = {}
_PROBLEMS: list[dict[str, str]] = []
_discovered = False


def define_slot(slot: str, interface: type[Adapter]) -> None:
    _INTERFACES[slot] = interface


def _check(slot: str, name: str, cls: type) -> None:
    if slot not in _INTERFACES:
        raise RegistryError(f"{cls.__qualname__}: unknown slot {slot!r}; slots: {sorted(_INTERFACES)}")
    if not NAME_PATTERN.match(name):
        raise RegistryError(f"{slot}:{name}: adapter names are lowercase letters, digits and _")
    iface = _INTERFACES[slot]
    if not (isinstance(cls, type) and issubclass(cls, iface)):
        raise RegistryError(f"{slot}:{name}: {cls!r} does not implement {iface.__name__}")
    caps = frozenset(cls.CAPABILITIES)
    unknown = caps - iface.KNOWN_CAPABILITIES
    if unknown:
        raise RegistryError(f"{slot}:{name}: unknown capabilities {sorted(unknown)}; "
                            f"{slot} knows {sorted(iface.KNOWN_CAPABILITIES)}")
    for cap, methods in iface.CAPABILITY_METHODS.items():
        done = [m for m in methods if _defined_below(cls, iface, m)]
        if cap in caps and len(done) != len(methods):
            missing = sorted(set(methods) - set(done))
            raise RegistryError(f"{slot}:{name} declares {cap!r} but does not implement {missing}")
        if cap not in caps and done:
            raise RegistryError(f"{slot}:{name} implements {done} but does not declare {cap!r}")
    missing = [m for m in iface.REQUIRED_METHODS if not _defined_below(cls, iface, m)]
    if missing:
        raise RegistryError(f"{slot}:{name}: does not implement {missing}")
    for req in cls.REQUIRES:
        kind, sep, what = req.partition(":")
        if kind not in REQUIREMENT_KINDS or not sep or not what:
            raise RegistryError(f"{slot}:{name}: requirement {req!r} is not one of {REQUIREMENT_KINDS} + ':what'")
    abstract = sorted(getattr(cls, "__abstractmethods__", ()))
    if abstract:
        raise RegistryError(f"{slot}:{name}: does not implement {abstract}")


def _defined_below(cls: type, iface: type, method: str) -> bool:
    """True when ``method`` is defined by ``cls`` or a class between it and the slot interface."""
    for k in cls.__mro__:
        if k is iface:
            return False
        if method in k.__dict__:
            return True
    return False


def _add(slot: str, name: str, cls: type) -> None:
    _check(slot, name, cls)
    have = _REGISTRY.setdefault(slot, {}).get(name)
    if have is not None and (have.__module__, have.__qualname__) != (cls.__module__, cls.__qualname__):
        raise RegistryError(f"{slot}:{name} is already {have.__module__}.{have.__qualname__}")
    cls.SLOT = slot
    cls.ADAPTER_NAME = name
    _REGISTRY[slot][name] = cls


def register(slot: str, name: str) -> Callable[[type], type]:
    """Class decorator for built-in adapters: ``@register("blob", "local")``."""
    def deco(cls: type) -> type:
        _add(slot, name, cls)
        return cls
    return deco


def _scan_builtin() -> None:
    for slot in _INTERFACES:
        pkg = f"rplat.adapters.{slot}"
        try:
            mod = importlib.import_module(pkg)
        except ModuleNotFoundError as e:
            if e.name == pkg:
                continue
            raise
        for info in sorted(pkgutil.iter_modules(mod.__path__), key=lambda i: i.name):
            if not info.name.startswith("_"):
                importlib.import_module(f"{pkg}.{info.name}")


def _load_entry_points() -> None:
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        slot, sep, name = ep.name.partition(".")
        where = f"entry point {ep.name} = {ep.value}"
        try:
            if not sep:
                raise RegistryError("entry point names are <slot>.<name>")
            have = _REGISTRY.get(slot, {}).get(name)
            if have is not None and have.__module__.startswith("rplat."):
                raise RegistryError(f"{slot}:{name} is a built-in adapter and cannot be replaced")
            _add(slot, name, ep.load())
        except Exception as e:  # noqa: BLE001 (an outside package must not take the platform down)
            _PROBLEMS.append({"name": f"{slot}:{name}" if sep else ep.name, "where": where,
                              "reason": f"{type(e).__name__}: {e}"})


def discover(refresh: bool = False) -> None:
    """Find every adapter once per process. ``refresh`` scans again (tests that add an outside package)."""
    global _discovered
    if _discovered and not refresh:
        return
    if refresh:
        for slot in _REGISTRY:
            for name in [n for n, c in _REGISTRY[slot].items() if not c.__module__.startswith("rplat.")]:
                del _REGISTRY[slot][name]
        _PROBLEMS.clear()
    _scan_builtin()
    _load_entry_points()
    _discovered = True


def adapters(slot: str) -> dict[str, type[Adapter]]:
    if slot not in _INTERFACES:
        raise KeyError(f"unknown slot {slot!r}; slots: {sorted(_INTERFACES)}")
    discover()
    return dict(_REGISTRY.get(slot, {}))


def get(slot: str, name: str) -> type[Adapter]:
    found = adapters(slot)
    if name not in found:
        raise KeyError(f"no adapter {name!r} for slot {slot!r}; known: {sorted(found)}")
    return found[name]


def create(slot: str, name: str, **config: Any) -> Any:
    """Build a configured adapter by slot and name."""
    return get(slot, name)(**config)


def problems() -> list[dict[str, str]]:
    """Outside adapters that were refused, with why."""
    discover()
    return [dict(p) for p in _PROBLEMS]
