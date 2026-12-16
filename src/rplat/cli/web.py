"""``rplat web``: the web app on this machine over the current home, signed in with a code printed here.

  uv run rplat demo --home ~/rplat-demo
  uv run rplat web --home ~/rplat-demo            # then open http://127.0.0.1:8765/web

Loopback only, no account, no email: see ``rplat.api.local_web``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json

DEFAULT_PORT = 8765  # rplat.api.local_web.DEFAULT_PORT (not imported here: rplat --help stays light)


def register(app: typer.Typer) -> None:
    @app.command("web")
    def web(
        ctx: typer.Context,
        home: Path = typer.Option(None, "--home", help="The home to serve (default: $RPLAT_HOME, else ~/.rplat)."),
        host: str = typer.Option("127.0.0.1", "--host", help="Loopback address to listen on (127.0.0.1 or ::1)."),
        port: int = typer.Option(DEFAULT_PORT, "--port", help="Port to listen on."),
        allow_fakes: bool = typer.Option(False, "--allow-fakes", help="Let this server run simulated stations "
                                         "(the web collect on sim6), for this home only."),
        as_json: bool = JsonOption,
    ) -> None:
        """Serve the web app on this machine only; sign in with the code this command prints."""
        from rplat.api.local_web import LocalWebRefused, build_app

        js = wants_json(ctx, as_json)
        if home is not None:
            home = Path(home).expanduser().resolve()
            os.environ["RPLAT_HOME"] = str(home)  # the config, and every command the server runs, use it

        def say(line: str) -> None:
            typer.echo(json.dumps({"line": line}) if js else line)

        try:
            app = build_app(home, host=host, port=port, allow_fakes=allow_fakes, say=say)
        except LocalWebRefused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(2) from None
        info = app.state.local_web
        emit({**info, "allow_fakes": bool(app.state.platform.config.allow_fakes)}, js,
             f"rplat web: serving home {info['home']} at {info['url']} (this machine only)\n"
             "sign in there with any email; the code prints here, nothing is emailed. Ctrl-C stops.")
        import uvicorn

        # proxy headers off: where a request came from is the socket's peer, never a header it sends
        uvicorn.run(app, host=info["host"], port=info["port"], log_level="warning", proxy_headers=False)
