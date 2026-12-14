"""The adapter registry: built-in adapters by package scan, outside adapters by entry point.

- Built in: every public module in ``rplat.adapters.<slot>`` is imported, and its ``@register`` classes land
  here. A new adapter is a new file; no shared list is edited.
- Outside packages: an entry point in group ``rplat.adapters`` named ``<slot>.<name>`` whose value is the class
  (``my_pkg.arm:MyArm``). The class states ``SLOT`` and ``ADAPTER_NAME`` itself, equal to the entry point name:
  the registry never changes a class, so an entry point cannot rename or alias one.
- Registration is checked, so a manifest cannot lie: the slot exists, the class implements that slot's
  interface, every capability is a known word for the slot, a capability is declared exactly when its
  methods are implemented, and an adapter that writes to motors is a fake or names its hardware.
- A built-in that fails a check is a bug and raises. An outside one is refused and listed in ``problems()``,
  so a broken package cannot take the platform down, replace a built-in, or reuse a class under a second name.
"""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
from importlib import metadata
from typing import Any, Callable

from rplat.slots.base import MOTOR_WRITE, NAME_PATTERN, REQUIREMENT_KINDS, Adapter, is_fake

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
    writes = [m for m, f in vars(iface).items() if getattr(f, MOTOR_WRITE, False) and _defined_below(cls, iface, m)]
    if writes and not is_fake(cls) and not any(r.startswith("hardware:") for r in cls.REQUIRES):
        raise RegistryError(f"{slot}:{name} implements motor writes {sorted(writes)}: it must be a fake or name its "
                            "hardware in REQUIRES ('hardware:...'), so no test or tool moves a real arm unasked")


def _defined_below(cls: type, iface: type, method: str) -> bool:
    """True when ``method`` is defined by ``cls`` or a class between it and the slot interface."""
    for k in cls.__mro__:
        if k is iface:
            return False
        if method in k.__dict__:
            return True
    return False


def _registered_as(cls: type) -> tuple[str, str] | None:
    for slot, found in _REGISTRY.items():
        for name, c in found.items():
            if c is cls:
                return slot, name
    return None


def _taken(slot: str, name: str, cls: type) -> None:
    have = _REGISTRY.get(slot, {}).get(name)
    if have is not None and (have.__module__, have.__qualname__) != (cls.__module__, cls.__qualname__):
        raise RegistryError(f"{slot}:{name} is already {have.__module__}.{have.__qualname__}")


def register(slot: str, name: str) -> Callable[[type], type]:
    """Class decorator for built-in adapters in ``rplat.adapters``: ``@register("blob", "local")``.

    Outside packages use an entry point instead (module docstring)."""
    def deco(cls: type) -> type:
        _check(slot, name, cls)
        _taken(slot, name, cls)
        if not cls.__module__.startswith("rplat.adapters."):
            raise RegistryError(f"{slot}:{name}: @register is for rplat.adapters; outside packages use an entry "
                                f"point in group {ENTRY_POINT_GROUP!r}")
        cls.SLOT = slot  # set once, where the class is defined
        cls.ADAPTER_NAME = name
        _REGISTRY.setdefault(slot, {})[name] = cls
        return cls
    return deco


def _add_outside(slot: str, name: str, cls: Any) -> None:
    """Register a class named by an entry point. Checks it and never changes it."""
    if not isinstance(cls, type):
        raise RegistryError(f"{slot}:{name}: the entry point must name a class, got {type(cls).__name__}")
    if cls.__module__.split(".")[0] == "rplat":
        raise RegistryError(f"{slot}:{name}: an entry point cannot name a built-in class ({cls.__module__})")
    if _registered_as(cls) is not None:
        raise RegistryError(f"{slot}:{name}: {cls.__qualname__} is already registered as "
                            "{}:{}".format(*_registered_as(cls)))
    own = (cls.__dict__.get("SLOT"), cls.__dict__.get("ADAPTER_NAME"))
    if own != (slot, name):
        raise RegistryError(f"{slot}:{name}: the class must state SLOT = {slot!r} and ADAPTER_NAME = {name!r} "
                            f"itself, it states {own}")
    _check(slot, name, cls)
    if name in _REGISTRY.get(slot, {}):
        have = _REGISTRY[slot][name]
        if have.__module__.startswith("rplat."):
            raise RegistryError(f"{slot}:{name} is a built-in adapter and cannot be replaced")
        raise RegistryError(f"{slot}:{name} is already {have.__module__}.{have.__qualname__}")
    _REGISTRY.setdefault(slot, {})[name] = cls


def _import_builtin(module: str) -> Any:
    """Import one built-in module. A failure is listed in ``problems()`` and the scan goes on, so one broken
    module cannot take ``rplat doctor`` down or leave discovery half done. Ctrl-C still stops it."""
    try:
        return importlib.import_module(module)
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        _PROBLEMS.append({"name": module, "where": f"built-in module {module}",
                          "reason": f"{type(e).__name__}: {' '.join(str(e).split())}"})
        return None


def _scan_builtin() -> None:
    for slot in _INTERFACES:
        pkg = f"rplat.adapters.{slot}"
        if importlib.util.find_spec(pkg) is None:
            continue
        mod = _import_builtin(pkg)
        if mod is None:
            continue
        for info in sorted(pkgutil.iter_modules(mod.__path__), key=lambda i: i.name):
            if not info.name.startswith("_"):
                _import_builtin(f"{pkg}.{info.name}")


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
            _add_outside(slot, name, ep.load())
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # noqa: BLE001 (SystemExit too: an outside package must not take rplat down)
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
