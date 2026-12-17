"""`rplat factory`: cycle time, throughput and interventions per hour over recorded sessions.

  rplat factory --session ses_a --session ses_b --takt 15

Exit 0 with the metrics. Exit 1 when they are incomplete (an episode with no start or end time, left out of every
rate; a session with no episodes; episodes that overlap or are out of time order) or refused (an end before its
start, sessions in two workspaces). Exit 2 for a session not in the index.
"""
from __future__ import annotations

from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json


def register(app: typer.Typer) -> None:
    @app.command("factory")
    def factory_cmd(ctx: typer.Context,
                    session: list[str] = typer.Option(..., "--session", help="Session to measure (repeat for more)."),
                    takt: float = typer.Option(None, "--takt", help="Takt time in seconds: count slower cycles."),
                    index: Path | None = typer.Option(None, "--index", help="Index directory (default: "
                                                      "<home>/index)."),
                    as_json: bool = JsonOption) -> None:
        """Factory metrics: cycle time, throughput and interventions per hour."""
        from rplat.config import Config
        from rplat.data.index import Index
        from rplat.eval.factory import FactoryRefused, from_index

        idx = Index(index if index is not None else Config.load().home / "index")
        for sid in dict.fromkeys(session):
            try:
                idx.session(sid)
            except KeyError:
                typer.echo(f"no session {sid} in the index {idx.root}", err=True)
                raise typer.Exit(2) from None
        try:
            m = from_index(idx, session, takt_s=takt)
        except FactoryRefused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(1) from None
        emit(m.to_dict(), wants_json(ctx, as_json), m.text())
        if not m.complete:
            raise typer.Exit(1)
