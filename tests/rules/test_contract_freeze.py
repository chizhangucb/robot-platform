"""The contract freeze (ADR 0010) as a check: a frozen surface changes only with a new ADR and a version bump.

Three surfaces are frozen, each with a version in the code and a fingerprint in ``frozen_contracts.json``:

- ``schema``: every record's exported JSON schema, the id prefixes and the fixed word lists (``SCHEMA_VERSION``).
- ``slots``: every slot interface (methods and signatures, capabilities, required and motor-write methods) and
  the value types they pass (``SLOTS_VERSION``).
- ``system0``: System 0's write API, ``Step``, ``SafetyLimits``, the station registry and the fixed bounds
  (``SYSTEM0_API_VERSION``).

A change to any of them fails here until it bumps that version and records the new fingerprint with the ADR that
decided it. Print the current fingerprints with ``uv run python tests/rules/test_contract_freeze.py``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FROZEN = Path(__file__).with_name("frozen_contracts.json")


def _digest(body: Any) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _sig(fn: Any) -> str:
    try:
        return str(inspect.signature(fn))
    except (TypeError, ValueError):
        return "?"


def _methods(cls: type) -> dict[str, str]:
    """Public methods and properties a class defines or inherits below ``object``, with their signatures."""
    out = {}
    for name in sorted(dir(cls)):
        if name.startswith("_") and name not in ("__init__", "__enter__", "__exit__"):
            continue
        attr = inspect.getattr_static(cls, name)
        if isinstance(attr, property):
            out[name] = "property"
        elif isinstance(attr, (staticmethod, classmethod)) or inspect.isfunction(attr):
            out[name] = _sig(getattr(cls, name))
    return out


def _dataclass(cls: type) -> dict[str, Any]:
    return {"fields": [[f.name, str(f.type), f.default is not dataclasses.MISSING
                        or f.default_factory is not dataclasses.MISSING] for f in dataclasses.fields(cls)],
            "frozen": cls.__dataclass_params__.frozen, "methods": _methods(cls)}


def schema_surface() -> dict[str, Any]:
    from rplat import schema
    from rplat.schema import vocab

    words = {n: sorted(v) for n, v in vars(vocab).items() if n.isupper() and isinstance(v, (frozenset, dict))}
    # which fields never change: not in the JSON schema, so listed here
    fixed = {c.record_kind(): {"write_once": bool(c.model_config.get("frozen")),
                               "frozen_fields": sorted(n for n, f in c.model_fields.items() if f.frozen)}
             for c in [*schema.ALL_RECORDS, *schema.FRAME_MODELS]}
    return {"records": schema.all_json_schemas(), "fixed": fixed, "prefixes": schema.PREFIXES, "words": words}


def slots_surface() -> dict[str, Any]:
    from rplat import slots
    from rplat.slots.base import motor_write_methods

    ifaces = {}
    for name, iface in slots.INTERFACES.items():
        ifaces[name] = {
            "class": iface.__name__, "methods": _methods(iface),
            "abstract": sorted(getattr(iface, "__abstractmethods__", ())),
            "known_capabilities": sorted(iface.KNOWN_CAPABILITIES),
            "capability_methods": {k: list(v) for k, v in sorted(iface.CAPABILITY_METHODS.items())},
            "flag_only": sorted(iface.FLAG_ONLY_CAPABILITIES), "required_methods": list(iface.REQUIRED_METHODS),
            "motor_writes": list(motor_write_methods(iface)),
        }
    values = {n: _dataclass(getattr(slots, n)) for n in sorted(slots.__all__)
              if dataclasses.is_dataclass(getattr(slots, n))}
    return {"slots": slots.SLOTS, "interfaces": ifaces, "adapter_base": _methods(slots.Adapter), "values": values,
            "registry": {n: _sig(getattr(slots, n)) for n in ("create", "get", "adapters", "register", "discover")}}


def system0_surface() -> dict[str, Any]:
    from rplat import safety

    return {
        "System0": _methods(safety.System0), "Step": _dataclass(safety.Step),
        "SafetyLimits": _dataclass(safety.SafetyLimits),
        "errors": {n: [b.__name__ for b in getattr(safety, n).__mro__[1:3]]
                   for n in ("SafetyError", "SafetyPartMissing", "StopLatched", "NotStarted", "GateRefused",
                             "NotAtSafePose")},
        "station": {n: _sig(getattr(safety, n)) for n in ("station_parts", "station_latch", "forget_station",
                                                           "reset_stations", "token_problems")},
        "StopLatch": _methods(safety.StopLatch),
        "bounds": {"CLAMPS": list(safety.CLAMPS), "MAX_POSE_AGE_S": safety.MAX_POSE_AGE_S,
                   "MAX_WATCHDOG_S": safety.MAX_WATCHDOG_S, "MAX_TOKEN_LIFETIME_NS": safety.MAX_TOKEN_LIFETIME_NS},
    }


def current() -> dict[str, tuple[int, str]]:
    from rplat import safety, schema, slots

    return {
        "schema": (schema.SCHEMA_VERSION, _digest(schema_surface())),
        "slots": (slots.SLOTS_VERSION, _digest(slots_surface())),
        "system0": (safety.SYSTEM0_API_VERSION, _digest(system0_surface())),
    }


def _frozen() -> dict[str, dict[str, dict[str, str]]]:
    return json.loads(FROZEN.read_text())


def test_every_frozen_surface_matches_its_recorded_version():
    frozen = _frozen()
    for surface, (version, digest) in current().items():
        entry = frozen[surface].get(str(version))
        assert entry is not None, (f"{surface} version {version} has no entry in {FROZEN.name}: record its "
                                   f"fingerprint and the ADR that decided it")
        assert entry["sha256"] == digest, (
            f"the frozen {surface} contract changed without a version bump. A change after the freeze needs a new "
            f"ADR and a version bump (ADR 0010); then add version {version + 1} with sha256 {digest}")


def test_every_version_names_an_adr_that_exists():
    for surface, versions in _frozen().items():
        for version, entry in versions.items():
            adr = ROOT / entry["adr"]
            assert adr.is_file() and adr.parent == ROOT / "docs" / "adr", f"{surface} v{version}: {entry['adr']}"


def test_versions_only_count_up():
    frozen = _frozen()
    for surface, (version, _) in current().items():
        assert max(int(v) for v in frozen[surface]) == version, f"{surface}: the code runs an older version"


def test_the_fingerprint_sees_a_change(monkeypatch):
    """The check is not vacuous: a new optional field on a record changes the schema fingerprint."""
    from rplat import schema

    before = _digest(schema_surface())
    real = schema.all_json_schemas

    def changed():
        out = real()
        out["episode"]["properties"]["sneaky"] = {"type": "string"}
        return out

    monkeypatch.setattr(schema, "all_json_schemas", changed)
    assert _digest(schema_surface()) != before
    monkeypatch.setattr(schema, "all_json_schemas", real)
    assert _digest(schema_surface()) == before


def test_the_fingerprint_sees_a_field_unfrozen(monkeypatch):
    from rplat.schema import Episode

    before = _digest(schema_surface())
    monkeypatch.setattr(Episode.model_fields["checkpoint_id"], "frozen", False)
    assert _digest(schema_surface()) != before


def test_the_fingerprint_sees_a_slot_or_system0_change(monkeypatch):
    from rplat import safety, slots

    before = _digest(slots_surface()), _digest(system0_surface())
    monkeypatch.setattr(slots.Robot, "KNOWN_CAPABILITIES", slots.Robot.KNOWN_CAPABILITIES | {"teleport"})
    monkeypatch.setattr(safety.System0, "command", lambda self, target, *, unchecked=False: None)
    after = _digest(slots_surface()), _digest(system0_surface())
    assert after[0] != before[0] and after[1] != before[1]


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    json.dump({k: {"version": v, "sha256": d} for k, (v, d) in current().items()}, sys.stdout, indent=2)
    print()
