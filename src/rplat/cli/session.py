"""`rplat session`: look at recorded sessions."""
from __future__ import annotations

from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json


def _index_dir(index: Path | None) -> Path:
    if index is not None:
        return index
    from rplat.config import Config

    return Config.load().home / "index"


def _render(d: dict) -> str:
    dur = f"{d['duration_s']:.1f} s" if d["duration_s"] is not None else "unknown"
    seal = "sealed" if d["sealed"] else "UNSEALED (a crash left it; the index lists the recovered copy)"
    lines = [f"session {d['session_id']}  mode {d['mode']}  {seal}",
             f"  station {d['station_id']}  snapshot {d['snapshot_id']}  duration {dur}  "
             f"{len(d['episodes'])} episodes  {len(d['streams'])} streams"]
    lines.append("streams")
    w = max((len(s["topic"]) for s in d["streams"]), default=10)
    for s in d["streams"]:
        rate = f"{s['rate_hz']:.1f} Hz" if s["rate_hz"] else "-"
        nominal = f"(nominal {s['nominal_hz']:g})" if s["nominal_hz"] else ""
        lines.append(f"  {s['topic']:<{w}}  {s['messages']:>7} msgs  {rate:>10} {nominal}".rstrip())
    lines.append("episodes")
    for e in d["episodes"] or []:
        dur = f"{e['duration_s']:.2f} s" if e["duration_s"] is not None else "open"
        flags = f"  flags {','.join(e['flags'])}" if e["flags"] else ""
        lines.append(f"  #{e['index']} {e['episode_id']}  {e['outcome']:<8} {e['frames']:>5} frames  {dur}"
                     f"  {e['end_reason'] or '-'}{flags}")
    if not d["episodes"]:
        lines.append("  (none)")
    return "\n".join(lines)


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Recorded sessions.", no_args_is_help=True)

    @grp.command("show")
    def show(ctx: typer.Context, session: str = typer.Argument(..., help="A session id, or the path of a .mcap file."),
             as_json: bool = JsonOption,
             index: Path | None = typer.Option(None, "--index", help="Index directory (default: <home>/index).")) -> None:
        """List a session's streams with their rates, and its episodes."""
        from rplat.data.index import Index, build_records, describe

        if session.endswith(".mcap") or Path(session).is_file():
            from rplat.data.session import SessionReader

            path = Path(session)
            reader = SessionReader(path)
            if not reader.sealed:
                typer.echo(f"{path} is unsealed: reading the whole chunks that reached the disk", err=True)
            b = build_records(reader)
            data = describe(b.session, b.streams, b.episodes)
        else:
            idx = Index(_index_dir(index))
            try:
                ses = idx.session(session)
            except KeyError:
                typer.echo(f"no session {session} in the index {idx.root}", err=True)
                raise typer.Exit(1) from None
            data = describe(ses, idx.streams(session), idx.episodes(session))
        emit(data, wants_json(ctx, as_json), _render(data))

    @grp.command("list")
    def list_(ctx: typer.Context, as_json: bool = JsonOption,
              index: Path | None = typer.Option(None, "--index", help="Index directory (default: <home>/index).")) -> None:
        """Sessions in the index."""
        from rplat.data.index import Index

        rows = [{"session_id": s.id, "mode": s.mode, "sealed": s.sealed, "started_at_ns": s.started_at_ns,
                 "ended_at_ns": s.ended_at_ns} for s in Index(_index_dir(index)).sessions()]
        text = "\n".join(f"{r['session_id']}  {r['mode']:<10} {'sealed' if r['sealed'] else 'unsealed'}"
                         for r in rows) or "no sessions"
        emit({"sessions": rows}, wants_json(ctx, as_json), text)

    app.add_typer(grp, name="session")
