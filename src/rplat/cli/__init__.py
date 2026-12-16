"""The `rplat` command line.

Command modules live in this package. Each one that wants to add commands defines
``register(app: typer.Typer) -> None`` and is found by name at startup, so a later PR
adds a file and edits no shared list. A group is a ``typer.Typer`` added inside ``register``.
Every command takes ``--json`` (also accepted before the command) and takes a
``typer.Context``: call ``emit(data, wants_json(ctx, as_json), text)`` to print results.

Keep module imports light: ``rplat --help`` must not pull in numpy, mujoco or sqlalchemy.
Import heavy things inside the command function.
"""
from __future__ import annotations

import importlib
import json
import pkgutil
from typing import Any

import typer

__all__ = ["build_app", "main", "emit", "wants_json", "JsonOption"]

JsonOption = typer.Option(False, "--json", help="Print machine-readable JSON.")


def emit(data: Any, as_json: bool, text: str | None = None) -> None:
    """Print ``data`` as JSON when asked, else ``text`` (or the data's string form)."""
    if as_json:
        typer.echo(json.dumps(data, indent=2, sort_keys=True))
    else:
        typer.echo(text if text is not None else str(data))


def wants_json(ctx: typer.Context, local: bool) -> bool:
    """True when ``--json`` was given on the command or before it (``rplat --json doctor``)."""
    root = ctx.find_root().obj or {}
    return bool(local or root.get("json"))


def _version() -> str:
    from importlib import metadata
    return metadata.version("rplat")


def build_app() -> typer.Typer:
    app = typer.Typer(name="rplat", help="Robot deployment platform.", no_args_is_help=True,
                      add_completion=False)

    def root(
        ctx: typer.Context,
        as_json: bool = typer.Option(False, "--json", is_eager=True, help="Print machine-readable JSON."),
        version: bool = typer.Option(False, "--version", is_eager=True, help="Show the version and exit."),
    ) -> None:
        ctx.obj = {"json": as_json}
        if version:
            emit({"version": _version()}, as_json, _version())
            raise typer.Exit()
        if ctx.invoked_subcommand is None:
            typer.echo(ctx.get_help())
            raise typer.Exit(2)

    app.callback(invoke_without_command=True)(root)

    for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{__name__}.{info.name}")
        register = getattr(mod, "register", None)
        if register is not None:
            register(app)
    return app


def main() -> None:
    import sys

    import yaml

    from rplat import yamlfile
    from rplat.config import ConfigError

    try:
        build_app()()
    except (ConfigError, yaml.YAMLError) as e:
        # PyYAML's own message quotes the source text; rplat's loader never raises it, but a stray one is said plain
        msg = f"not valid YAML: {yamlfile.plain_error(e, 0)}" if isinstance(e, yaml.MarkedYAMLError) else str(e)
        typer.echo(" ".join(msg.split()), err=True)
        sys.exit(2)
