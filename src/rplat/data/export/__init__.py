"""Exports of a dataset revision: ``lerobot`` (v3.0), ``gr00t`` and ``rlds``. See ``rplat.data.export.base``."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rplat.data.export.base import EXPORTER_VERSION, ExportRefused, Exported, export_decision

__all__ = ["EXPORTER_VERSION", "ExportRefused", "Exported", "export_decision", "FORMATS", "export_revision"]

FORMATS = ("lerobot", "gr00t", "rlds")


def export_revision(ds: Any, revision: Any, fmt: str, out: Any, *, fps: int | None = None) -> Exported:
    """Export ``revision`` as ``fmt`` into the new directory ``out``. Raises ``ExportRefused`` (and logs it) for
    any episode that may not be exported, or any refusal of the training view."""
    import importlib

    if fmt not in FORMATS:
        raise ValueError(f"unknown export format {fmt!r}, expected one of {list(FORMATS)}")
    mod = {"lerobot": "lerobot_v3", "gr00t": "gr00t", "rlds": "rlds"}[fmt]
    fn: Callable[..., Exported] = importlib.import_module(f"rplat.data.export.{mod}").export
    return fn(ds, revision, out, fps=fps)
