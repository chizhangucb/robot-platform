"""The contract freeze (ADR 0010) as a check: a frozen surface changes only with a new ADR and a version bump.

Three surfaces are frozen, each with a version in the code and a fingerprint in ``frozen_contracts.json``:

- ``schema``: the exported JSON schema of every pydantic model in ``rplat.schema`` (records, frames, chunks and
  every value part), the id prefixes and the fixed word lists (``SCHEMA_VERSION``).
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
    """Public methods and properties a class defines or inherits below ``object``, with their signatures.

    A property is recorded with its getter's signature (so its return annotation) and whether it can be set.
    """
    out = {}
    for name in sorted(dir(cls)):
        if name.startswith("_") and name not in ("__init__", "__enter__", "__exit__"):
            continue
        attr = inspect.getattr_static(cls, name)
        if isinstance(attr, property):
            out[name] = f"property{_sig(attr.fget)}" + (" settable" if attr.fset else "")
        elif isinstance(attr, (staticmethod, classmethod)) or inspect.isfunction(attr):
            out[name] = _sig(getattr(cls, name))
    return out


def _default(f: dataclasses.Field) -> str | None:
    """The default a field gets, as text: a changed default or default factory is a changed contract."""
    if f.default is not dataclasses.MISSING:
        return repr(f.default)
    if f.default_factory is not dataclasses.MISSING:
        return "factory " + repr(f.default_factory())  # value types only (dict, tuple): the same every call
    return None


def _factory(make: Any) -> str:
    """A default factory as text. A value type is called (its default is the contract); a function such as ``now``
    is named, not called, since its value changes with every call."""
    if isinstance(make, type):
        return f"{make.__qualname__}: {make()!r}"
    return f"{make.__module__}.{make.__qualname__}"


def _dataclass(cls: type) -> dict[str, Any]:
    return {"fields": [[f.name, str(f.type), _default(f)] for f in dataclasses.fields(cls)],
            "frozen": cls.__dataclass_params__.frozen, "methods": _methods(cls)}


_VALUES = frozenset({"default", "examples", "const", "enum"})  # schema keys whose value is data, kept whole


def _strip_descriptions(node: Any) -> Any:
    """JSON schema without ``description`` text: pydantic fills it from docstrings, and wording is not contract.

    Only the schema's own annotation is dropped: a string ``description`` on a schema node. A field called
    ``description`` (under ``properties``) and anything inside a default, example, const or enum value stay.
    """
    if isinstance(node, dict):
        return {k: (v if k in _VALUES else
                    {n: _strip_descriptions(s) for n, s in v.items()} if k == "properties" and isinstance(v, dict)
                    else _strip_descriptions(v))
                for k, v in node.items() if not (k == "description" and isinstance(v, str))}
    if isinstance(node, list):
        return [_strip_descriptions(v) for v in node]
    return node


def schema_models() -> dict[str, type]:
    """Every pydantic model defined in ``rplat.schema``: records, frames and every value inside or beside them
    (``ActionChunk``, the policy's return type, included), keyed by module and name."""
    import importlib
    import pkgutil

    from pydantic import BaseModel

    from rplat import schema

    out = {}
    for info in pkgutil.iter_modules(schema.__path__):
        mod = importlib.import_module(f"rplat.schema.{info.name}")
        for obj in vars(mod).values():
            if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == mod.__name__:
                out[f"{obj.__module__}.{obj.__qualname__}"] = obj
    return out


def _model(cls: Any) -> dict[str, Any]:
    return {"schema": _strip_descriptions(cls.model_json_schema(mode="validation")),
            "write_once": bool(cls.model_config.get("frozen")),
            "frozen_fields": sorted(n for n, f in cls.model_fields.items() if f.frozen),
            "factory_defaults": {n: _factory(f.default_factory) for n, f in cls.model_fields.items()
                                 if f.default_factory is not None}}


def schema_surface() -> dict[str, Any]:
    from rplat import schema
    from rplat.schema import vocab

    words = {n: sorted(v) for n, v in vars(vocab).items() if n.isupper() and isinstance(v, (frozenset, dict))}
    # which fields never change and what a default factory gives: neither is in the JSON schema, so listed here
    fixed = {c.record_kind(): {"write_once": bool(c.model_config.get("frozen")),
                               "frozen_fields": sorted(n for n, f in c.model_fields.items() if f.frozen),
                               "factory_defaults": {n: _factory(f.default_factory) for n, f in c.model_fields.items()
                                                    if f.default_factory is not None}}
             for c in [*schema.ALL_RECORDS, *schema.FRAME_MODELS]}
    return {"records": _strip_descriptions(schema.all_json_schemas()), "fixed": fixed,
            "models": {k: _model(c) for k, c in sorted(schema_models().items())}, "prefixes": schema.PREFIXES,
            "words": words}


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


# ---------------------------------------------------------------- F11 review: what must and must not count


def _blocks():
    import pytest

    with pytest.raises(AssertionError, match="changed without a version bump"):
        test_every_frozen_surface_matches_its_recorded_version()


def test_a_record_docstring_is_not_a_contract_change(monkeypatch):
    from rplat.schema import Episode

    baseline = current()["schema"]
    try:
        monkeypatch.setattr(Episode, "__doc__", Episode.__doc__ + " Clarified wording only.")
        Episode.model_rebuild(force=True)
        assert "Clarified" in Episode.model_json_schema()["description"]  # pydantic did pick it up
        assert current()["schema"] == baseline
        test_every_frozen_surface_matches_its_recorded_version()
    finally:
        monkeypatch.undo()
        Episode.model_rebuild(force=True)


def test_a_field_called_description_still_counts(monkeypatch):
    from rplat import schema

    real = schema.all_json_schemas

    def renamed():
        out = real()
        props = out["episode"]["properties"]
        props["description"] = props.pop("failure_label")
        return out

    before = _digest(schema_surface())
    monkeypatch.setattr(schema, "all_json_schemas", renamed)
    assert _digest(schema_surface()) != before


def test_a_default_holding_a_description_key_still_counts(monkeypatch):
    """Codex round 2: a default value is data. A ``description`` key inside it is not docstring text."""
    from rplat.schema import DeviceBinding

    before = current()["schema"]
    field = DeviceBinding.model_fields["params"]
    try:
        monkeypatch.setattr(field, "default", {"description": "different default"})
        DeviceBinding.model_rebuild(force=True)
        binding = DeviceBinding(role="cam", kind="camera", adapter="fake", serial="test")
        assert dict(binding.params) == {"description": "different default"}
        assert current()["schema"] != before
        _blocks()
    finally:
        monkeypatch.undo()
        DeviceBinding.model_rebuild(force=True)
    assert _strip_descriptions({"description": "x", "default": {"description": "kept"},
                                "examples": [{"description": "kept"}], "const": {"description": "kept"},
                                "properties": {"description": {"type": "string", "description": "x"}}}) == {
        "default": {"description": "kept"}, "examples": [{"description": "kept"}],
        "const": {"description": "kept"}, "properties": {"description": {"type": "string"}}}


def test_a_new_record_field_blocks(monkeypatch):
    from pydantic import create_model

    from rplat import schema

    changed = create_model("Episode", __base__=schema.Episode, new_field=(str, ""))
    monkeypatch.setattr(schema, "ALL_RECORDS", [changed if c is schema.Episode else c for c in schema.ALL_RECORDS])
    _blocks()


def test_a_changed_record_default_factory_blocks(monkeypatch):
    from rplat.schema import Episode, InitialCondition

    field = Episode.model_fields["initial_condition"]
    monkeypatch.setattr(field, "default_factory", lambda: InitialCondition(seed=3))
    _blocks()


def test_a_changed_default_factory_on_a_slot_value_blocks(monkeypatch):
    from rplat import slots

    original = slots.PlanStep
    namespace = {"__annotations__": original.__annotations__, "__module__": original.__module__,
                 "__doc__": original.__doc__, "args": dataclasses.field(default_factory=lambda: {"unexpected": 1}),
                 "note": ""}
    changed = dataclasses.dataclass(type(original.__name__, (), namespace))
    assert changed("move").args == {"unexpected": 1}
    monkeypatch.setattr(slots, "PlanStep", changed)
    _blocks()


def test_a_changed_plain_default_on_a_slot_value_blocks(monkeypatch):
    from rplat import slots

    original = slots.PolicyInput
    namespace = {"__annotations__": original.__annotations__, "__module__": original.__module__,
                 "__doc__": original.__doc__, "instruction": "changed", "time_ns": 0}
    changed = dataclasses.dataclass(frozen=True)(type(original.__name__, (), namespace))
    assert changed({}).instruction == "changed"
    monkeypatch.setattr(slots, "PolicyInput", changed)
    _blocks()


def test_a_changed_property_return_type_blocks(monkeypatch):
    from rplat import slots

    def dof(self) -> str:
        return "six"

    monkeypatch.setattr(slots.EquipmentProfile, "dof", property(dof))
    _blocks()


def test_a_renamed_slot_method_blocks(monkeypatch):
    from rplat import slots

    monkeypatch.setattr(slots.Robot, "observe_renamed", slots.Robot.observe, raising=False)
    monkeypatch.delattr(slots.Robot, "observe")
    _blocks()


def test_a_new_capability_blocks(monkeypatch):
    from rplat import slots

    monkeypatch.setattr(slots.Robot, "KNOWN_CAPABILITIES", slots.Robot.KNOWN_CAPABILITIES | {"teleport"})
    _blocks()


def test_slot_docstrings_do_not_block(monkeypatch):
    from rplat import slots

    monkeypatch.setattr(slots.Robot, "__doc__", "Only new explanatory wording")
    monkeypatch.setattr(slots.Robot.observe, "__doc__", "Only new explanatory wording")
    test_every_frozen_surface_matches_its_recorded_version()


def test_dict_order_does_not_block(monkeypatch):
    from rplat import schema, slots

    monkeypatch.setattr(schema, "PREFIXES", dict(reversed(list(schema.PREFIXES.items()))))
    monkeypatch.setattr(slots, "INTERFACES", dict(reversed(list(slots.INTERFACES.items()))))
    monkeypatch.setattr(slots.Robot, "CAPABILITY_METHODS", dict(reversed(list(slots.Robot.CAPABILITY_METHODS.items()))))
    test_every_frozen_surface_matches_its_recorded_version()


def test_a_comment_only_source_edit_does_not_block(monkeypatch):
    from rplat import slots
    from rplat.slots import models

    namespace = dict(vars(models))
    source = Path(models.__file__).read_text().replace("class PolicyInput:", "class PolicyInput:  # review comment")
    exec(compile(source, models.__file__, "exec"), namespace)  # noqa: S102 (our own module, edited in memory)
    monkeypatch.setattr(slots, "PolicyInput", namespace["PolicyInput"])
    test_every_frozen_surface_matches_its_recorded_version()


def test_the_reported_platform_does_not_change_the_fingerprints(monkeypatch):
    import os

    baseline = current()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "name", "nt")
    assert current() == baseline


def test_no_fingerprint_holds_a_memory_address():
    for surface in (schema_surface, slots_surface, system0_surface):
        assert " at 0x" not in json.dumps(surface(), default=str), surface.__name__


def test_every_schema_model_is_in_the_fingerprint():
    """Grok review: ``ActionChunk`` was in no record, so a field added to it passed the freeze."""
    import pydantic

    from rplat import schema

    covered = set(schema_surface()["models"])
    found = {f"{c.__module__}.{c.__qualname__}" for c in vars(schema).values()
             if isinstance(c, type) and issubclass(c, pydantic.BaseModel)}
    assert found and found <= covered, sorted(found - covered)
    for name in ("ActionChunk", "PredictedStates", "PredictedFrame", "ObservationPart", "ActionPart",
                 "InitialCondition", "TrialSpec", "Frame"):
        assert any(k.endswith("." + name) for k in covered), name


def test_a_new_field_on_the_policy_return_type_blocks(monkeypatch):
    from pydantic import create_model

    from rplat.schema import actions

    changed = create_model("ActionChunk", __base__=actions.ActionChunk, __module__=actions.__name__,
                           sneaky=(str, ""))
    monkeypatch.setattr(actions, "ActionChunk", changed)
    _blocks()


# ---------------------------------------------------------------- known answers: ids and digests never drift

SES = "ses_" + "0" * 16


def test_derived_ids_match_their_known_answers():
    from rplat.schema import ID_ALPHABET, derived_id, event_id, stream_id

    # worked by hand from ADR 0009: sha256 over NUL-joined parts, first 80 bits, Crockford base32, big end first
    n = int.from_bytes(hashlib.sha256(b"a\x00b").digest()[:10], "big")
    by_hand = "ck_" + "".join(ID_ALPHABET[(n >> (5 * i)) & 31] for i in reversed(range(16)))
    assert derived_id("ck", "a", "b") == by_hand == "ck_b6s73bgvqjrx67a1"
    assert derived_id("ds", "") == "ds_werc8gmrzge196qv"
    assert stream_id(SES, "/arm/follower/joint_states") == "strm_0pb91712y2d9vf4d"
    assert event_id(SES, "/session/events", 0) == "ev_b538jdqn5q8c5new"
    assert event_id(SES, "/session/events", 7) == "ev_7hyh84q5kphj7r7n"


def test_the_snapshot_digest_matches_its_known_answer():
    from rplat.schema import DeviceBinding, StationSnapshot

    arm = DeviceBinding(role="follower", kind="arm", adapter="kinematic", serial="kinematic-follower",
                        joint_names=("a", "b"), command_space="joint_position")
    snap = StationSnapshot(workspace_id="ws_" + "0" * 16, station_id="sta_" + "0" * 16, version=1, devices=[arm],
                           safety_profile={"max_speed": [1.0, 1.0]})
    assert snap.digest == snap.content_digest() == "000e6636b395247d1df3711fdfd2b339fdf71b3f799b8a8e8bd96646dd547800"


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    json.dump({k: {"version": v, "sha256": d} for k, (v, d) in current().items()}, sys.stdout, indent=2)
    print()
