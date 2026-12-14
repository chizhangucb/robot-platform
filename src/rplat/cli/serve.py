"""``rplat serve``: run the API in this process."""
from __future__ import annotations

import os

import typer

from rplat.cli import JsonOption, emit, wants_json


def register(app: typer.Typer) -> None:
    @app.command("serve")
    def serve(
        ctx: typer.Context,
        host: str = typer.Option("127.0.0.1", "--host", help="Address to listen on."),
        port: int = typer.Option(0, "--port", help="Port; default $PORT, else 8000."),
        as_json: bool = JsonOption,
    ) -> None:
        """Serve the API (health is open; every other route needs login)."""
        import uvicorn

        from rplat.api import create_app

        port = port or int(os.environ.get("PORT") or 8000)
        emit({"host": host, "port": port}, wants_json(ctx, as_json), f"serving on http://{host}:{port}")
        # behind Railway's proxy: trust X-Forwarded-* so redirects keep https
        uvicorn.run(create_app(), host=host, port=port, log_level="info", proxy_headers=True, forwarded_allow_ips="*")
