"""`rplat lineage <id>`: the chain from any record back to its snapshot, dataset revision, checkpoint and plan."""
from __future__ import annotations

import typer

from rplat.cli import JsonOption, emit, wants_json


def _platform():
    from rplat.platform import Platform

    return Platform()


def register(app: typer.Typer) -> None:
    @app.command("lineage")
    def lineage_cmd(
        ctx: typer.Context,
        id: str = typer.Argument(..., help="Any record id, for example ck_... or tr_..."),
        as_json: bool = JsonOption,
        workspace: str = typer.Option(None, "--workspace", help="Only look inside this workspace (ws_...)."),
        impact: bool = typer.Option(False, "--impact", help="List what depended on it instead of what it came from."),
    ) -> None:
        """Print what ``id`` came from (or with --impact, what depended on it), inside its own workspace."""
        from rplat.store.lineage import impact as impact_of
        from rplat.store.lineage import lineage as lineage_of
        from rplat.store.lineage import record_class
        from rplat.store.scope import scoped

        cls = record_class(id)
        if cls is None:
            raise typer.BadParameter(f"{id!r} is not a record id")
        meta = _platform().meta
        try:
            rec = meta.get(cls, id)
        except KeyError:
            typer.echo(f"error: {id} not found", err=True)
            raise typer.Exit(1) from None
        if workspace is not None and workspace != rec.workspace_id:
            typer.echo(f"error: {id} not found", err=True)  # the same words as a missing one
            raise typer.Exit(1)
        store = scoped(meta, rec.workspace_id)
        nodes = impact_of(store, id) if impact else lineage_of(store, id)
        title = "depended on" if impact else "came from"
        lines = [f"{id} ({rec.workspace_id}) {title}:" if impact else f"{id} ({rec.workspace_id})"]
        for n in nodes[(0 if impact else 1):]:
            gone = "" if n.found else "  (not stored)"
            lines.append(f"{'  ' * n.depth}{n.kind} {n.id}  via {n.via}{gone}")
        if len(lines) == 1:
            lines.append("  nothing" if impact else "  no references")
        emit({"id": id, "workspace_id": rec.workspace_id, "direction": "impact" if impact else "lineage",
              "nodes": [n.to_dict() for n in nodes]}, wants_json(ctx, as_json), "\n".join(lines))
