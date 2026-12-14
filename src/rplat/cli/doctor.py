"""`rplat doctor`: what is installed, what is missing, and what each missing piece blocks."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any

import typer

from rplat.cli import emit, wants_json


@dataclass(frozen=True)
class Extra:
    """An optional package that unlocks real adapters. Checked without importing it."""
    name: str
    module: str
    install: str
    blocks: list[str] = field(default_factory=list)  # what is blocked, in user terms


# Optional extras named in PLAN.md. Later PRs that add an extra add a line here.
EXTRAS: list[Extra] = [
    Extra("lerobot", "lerobot", "uv pip install lerobot",
          ["the ACT and SmolVLA policies", "LeRobot training", "the SO-101 arm"]),
]

# What an unavailable adapter blocks, in user terms, for adapters whose manifest does not say (``BLOCKS``).
# New adapters state ``BLOCKS`` in their own file instead of adding a line here.
ADAPTER_BLOCKS: dict[str, str] = {
    "blob:s3": "cloud file storage and sync",
    "meta:postgres": "the shared server database",
}

_STR = {"type": "string"}
REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["schema_version", "version", "python", "slots", "extras", "missing"],
    "properties": {
        "schema_version": {"const": 1},
        "version": _STR,
        "python": _STR,
        "slots": {"type": "array", "items": {
            "type": "object", "required": ["slot", "adapters"],
            "properties": {"slot": _STR, "adapters": {"type": "array", "items": {
                "type": "object", "required": ["name", "available", "reason"],
                "properties": {"name": _STR, "available": {"type": "boolean"}, "reason": _STR,
                               "fake": {"type": "boolean"},
                               "capabilities": {"type": "array", "items": _STR}}}}}}},
        "extras": {"type": "array", "items": {
            "type": "object", "required": ["name", "installed", "install", "blocks"],
            "properties": {"name": _STR, "installed": {"type": "boolean"}, "install": _STR,
                           "blocks": {"type": "array", "items": _STR}}}},
        "missing": {"type": "array", "items": {
            "type": "object", "required": ["kind", "name", "reason", "blocks"],
            "properties": {"kind": {"enum": ["extra", "adapter"]}, "name": _STR, "reason": _STR,
                           "blocks": {"type": "array", "items": _STR}}}},
    },
}


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def blocks_of(slot: str, name: str, cls: type) -> str:
    """What an unavailable adapter blocks: its manifest's ``BLOCKS``, else ``ADAPTER_BLOCKS``, else its name."""
    return getattr(cls, "BLOCKS", "") or ADAPTER_BLOCKS.get(f"{slot}:{name}", f"the {slot} adapter {name}")


def build_report(extras: list[Extra] | None = None,
                 adapter_map: dict[str, dict[str, type]] | None = None) -> dict[str, Any]:
    import sys
    from rplat import slots

    extras = EXTRAS if extras is None else extras
    missing: list[dict[str, Any]] = []
    slot_rows = []
    for slot in slots.SLOTS:
        found = slots.adapters(slot) if adapter_map is None else adapter_map.get(slot, {})
        rows = []
        for name, cls in sorted(found.items()):
            ok, why = cls.available()
            rows.append({"name": name, "available": ok, "reason": why, "fake": bool(getattr(cls, "FAKE", False)),
                         "capabilities": sorted(getattr(cls, "CAPABILITIES", ()))})
            if not ok:
                missing.append({"kind": "adapter", "name": f"{slot}:{name}", "reason": why,
                                "blocks": [blocks_of(slot, name, cls)]})
        slot_rows.append({"slot": slot, "adapters": rows})
    if adapter_map is None:
        for p in slots.problems():
            missing.append({"kind": "adapter", "name": p["name"], "reason": f"refused {p['where']}: {p['reason']}",
                            "blocks": [f"the outside adapter {p['name']}"]})

    extra_rows = []
    for e in extras:
        ok = _installed(e.module)
        extra_rows.append({"name": e.name, "installed": ok, "install": e.install, "blocks": list(e.blocks)})
        if not ok:
            missing.append({"kind": "extra", "name": e.name, "reason": f"missing package {e.module}",
                            "blocks": list(e.blocks)})
    from importlib import metadata
    return {"schema_version": 1, "version": metadata.version("rplat"),
            "python": sys.version.split()[0], "slots": slot_rows, "extras": extra_rows, "missing": missing}


def _render(report: dict[str, Any]) -> str:
    out = [f"rplat {report['version']} (python {report['python']})", "", "Slots"]
    for s in report["slots"]:
        if not s["adapters"]:
            out.append(f"  {s['slot']}: no adapters registered")
            continue
        parts = [a["name"] + (" (tests only)" if a.get("fake") else "")
                 + ("" if a["available"] else f" (unavailable: {a['reason']})") for a in s["adapters"]]
        out.append(f"  {s['slot']}: " + ", ".join(parts))
    out += ["", "Extras"]
    for e in report["extras"]:
        out.append(f"  {e['name']}: " + ("installed" if e["installed"] else f"missing ({e['install']})"))
    out += ["", "Missing"]
    if not report["missing"]:
        out.append("  nothing")
    for m in report["missing"]:
        out.append(f"  {m['name']} ({m['reason']}) blocks: {', '.join(m['blocks']) or 'nothing'}")
    return "\n".join(out)


def register(app: typer.Typer) -> None:
    @app.command("doctor")
    def doctor(ctx: typer.Context, as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON.")) -> None:
        """Report slots, adapters, what is installed, what is missing and what it blocks."""
        report = build_report()
        emit(report, wants_json(ctx, as_json), _render(report))
