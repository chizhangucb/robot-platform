"""`rplat index rebuild`: catch-up indexing and the import sweep, on demand (CHI-988).

  rplat index rebuild

Rebuilds the index from the raw session folder under the index lock, so it is safe next to a running collect, run
or import: whatever they publish waits for it and lands after it. It reads every sealed file, the ones catch-up
skips included (sessions from before the ``recording_complete`` marker), sweeps every import that stopped before
its index switch (``rplat.data.import_journal``), and prints one line for each session it caught up and each import
it swept or quarantined. Run it twice in a row and the second run changes nothing.

What it never does on its own:

- recover an unsealed file the index does not list: a run that is still recording has one too, and nothing on disk
  tells them apart. Such a file is left as it is with a line; ``--recover-unsealed`` recovers it once no run writes.
- unlist a session whose raw file is not in the folder (moved, lost, indexed from somewhere else) or whose file name
  now holds another session (a file name says where a session was, not what is there now): it refuses, naming each
  one; ``--unlist-missing`` unlists them (their labels are archived in ``label_dropped``, never deleted), and a file
  that took such a name is then read like any file no index lists.
- recover or index again a file the index lists whose bytes are not the ones indexed (cut short, copied over), or
  that is unsealed and was never recovered: it refuses, naming the file and its session; ``--recover-unsealed`` reads
  it again. A listed file that cannot be read always refuses.

Every file the index lists is checked against its row by identity (its session id and sha256) before anything is
read, recovered, swept or switched (``Index.rebuild(check_listed=True)``), so a refusal changes nothing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from rplat.cli import JsonOption, emit, wants_json


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="The index of raw sessions.", no_args_is_help=True)

    @grp.command("rebuild")
    def rebuild(
        ctx: typer.Context,
        index: Path = typer.Option(None, "--index", help="Index directory (default: <home>/index)."),
        raw_dir: Path = typer.Option(None, "--raw-dir", help="Raw session folder (default: <home>/sessions)."),
        recover_unsealed: bool = typer.Option(False, "--recover-unsealed", help="Also recover and index unsealed "
                                              "files no index lists (a crash left them), and read again a listed file "
                                              "whose bytes changed. Only when no collect or run is writing on this "
                                              "home: a file being written is unsealed too."),
        unlist_missing: bool = typer.Option(False, "--unlist-missing", help="Unlist indexed sessions whose raw file "
                                            "is not in the folder (their labels are archived, not deleted)."),
        as_json: bool = JsonOption,
    ) -> None:
        """Rebuild the index from the raw files: catch up sealed sessions no index lists, sweep stopped imports,
        print a line for each. Exit 0 when done, 2 when refused (nothing changed)."""
        from rplat.config import Config

        cfg = Config.load()
        raw = raw_dir or cfg.home / "sessions"
        if not raw.is_dir():
            typer.echo(f"refused: no raw session folder at {raw}: a rebuild from it would unlist every session",
                       err=True)
            raise typer.Exit(2)
        out = _rebuild(cfg, index or cfg.home / "index", raw, recover_unsealed=recover_unsealed,
                       unlist_missing=unlist_missing)
        emit(out, wants_json(ctx, as_json), _render(out))

    app.add_typer(grp, name="index")


def _rebuild(cfg: Any, index_dir: Path, raw: Path, *, recover_unsealed: bool, unlist_missing: bool) -> dict[str, Any]:
    from rplat.data.index import Index, RebuildError
    from rplat.platform import Platform

    platform = Platform(cfg)
    idx = Index(index_dir)
    with idx.locked():  # one decision: nothing is published between the check, the rebuild and the meta records
        before = {r["session_id"]: r for r in idx.rows("session")}
        try:  # every listed file is checked by identity first (session id, sha256), never by its name alone
            ids = idx.rebuild(raw, meta=platform.meta, recover_unsealed=recover_unsealed, check_listed=True,
                              unlist_missing=unlist_missing)
        except RebuildError as e:
            for line in idx.finished:  # opening the index finished stopped generate runs: said, never hidden
                typer.echo(f"  {line}", err=True)
            for sid, why in sorted(e.missing.items()):
                typer.echo(f"  {sid}: {why}", err=True)
            for name, why in sorted(e.bad.items()):
                typer.echo(f"  {name}: {why}", err=True)
            if e.missing:
                typer.echo(f"refused: the rebuild would unlist {len(e.missing)} indexed session(s) whose raw file is "
                           f"not in {raw} or is not the file indexed; put the files back, or pass --unlist-missing "
                           "(their labels are archived, not deleted). The index was not rebuilt.", err=True)
            if e.bad:
                typer.echo(f"refused: {len(e.bad)} raw file(s) cannot be indexed; the index is as it was", err=True)
            raise typer.Exit(2) from None
        caught = [sid for sid in ids if sid not in before]
        problems: list[str] = []
        stored = _store_records(idx, platform.meta, raw, problems)
    sessions = {r["session_id"]: r for r in idx.rows("session")}
    return {
        "index": str(index_dir), "raw_dir": str(raw), "sessions": len(ids),
        "changed": bool(idx.switched or idx.swept or idx.finished or any(stored.values())),
        "meta_problems": problems,
        "caught_up": [{"session_id": sid, "raw_log_key": sessions[sid]["raw_log_key"],
                       "episodes": sessions[sid]["num_episodes"], "meta_records": stored.get(sid, 0)}
                      for sid in caught],
        "meta_completed": {sid: n for sid, n in sorted(stored.items()) if n and sid not in caught},
        "unlisted": [{"session_id": sid, "raw_log_key": before[sid]["raw_log_key"],
                      "why": idx.incomplete_imports.get(sid) or idx.unlisted_why.get(sid)
                      or "its raw file is not in the folder"}
                     for sid in sorted(set(before) - set(ids))],
        "swept": list(idx.swept), "finished_generates": list(idx.finished),
        "reread": dict(sorted(idx.reread.items())),
        "left_out": {**{sid: why for sid, why in sorted(idx.incomplete_imports.items()) if sid not in before},
                     **{name: why for name, why in sorted(idx.left_unsealed.items())}},
        "labels_archived": len(idx.dropped_labels),
    }


def _store_records(idx: Any, meta: Any, raw: Path, problems: list[str]) -> dict[str, int]:
    """The meta session and episode records a catch-up stores (``rplat.station.loop.index_session``), for every
    captured session the rebuilt index lists whose records the store does not hold: the ones this rebuild caught up,
    and any an earlier rebuild could not store. Each is inserted only while it is still absent, so an outcome or
    label a run stored meanwhile is never replaced. An imported or generated session has none (its import or run
    never stores them), so it gets none here. A record the store refuses is named in ``problems`` and tried again
    by the next rebuild; the index stays rebuilt."""
    from rplat.data.generate_journal import MARKER
    from rplat.data.index import IMPORT_EVENT
    from rplat.data.session import SessionReader
    from rplat.schema import Episode, Session
    from rplat.store.integrity import StaleVersion

    snap = idx.snapshot(("session", "episode", "event"))
    imported = {r["session_id"] for r in snap["event"] if r["type"] == IMPORT_EVENT}
    have_ses = {s.id for s in meta.find(Session)}
    have_eps = {e.id for e in meta.find(Episode)}
    by_session: dict[str, list[dict[str, Any]]] = {}
    for e in snap["episode"]:
        by_session.setdefault(e["session_id"], []).append(e)
    out: dict[str, int] = {}
    for row in snap["session"]:
        sid = row["session_id"]
        eps = by_session.get(sid, [])
        if sid in imported or (sid in have_ses and all(e["episode_id"] in have_eps for e in eps)):
            continue
        try:
            if SessionReader(raw / Path(row["raw_log_key"] or "").name).metadata_record(MARKER) is not None:
                continue  # generated
        except Exception:  # noqa: BLE001 - the rebuild just read it; if it cannot be read now, store nothing
            continue
        recs = [Session.model_validate_json(row["record_json"]), *(Episode.model_validate_json(e["record_json"])
                                                                   for e in eps)]
        n = 0
        for rec in recs:
            if meta.try_get(type(rec), rec.id) is not None:
                continue
            try:
                meta.put_if_unmoved(rec, {(rec.record_kind(), rec.id): None})
                n += 1
            except StaleVersion:
                continue  # stored meanwhile by the run itself: its record wins
            except Exception as e:  # noqa: BLE001 - said, never a traceback after the index switched
                problems.append(f"{rec.record_kind()} {rec.id} not stored in the meta store: {type(e).__name__}: {e}")
        out[sid] = n
    return out


def _render(d: dict[str, Any]) -> str:
    lines = [f"  {x}" for x in d["finished_generates"]]
    lines += [f"  {x}" for x in d["swept"]]
    for c in d["caught_up"]:
        lines.append(f"  caught up {c['raw_log_key']}: session {c['session_id']}, {c['episodes']} episode(s)"
                     + (f", {c['meta_records']} meta record(s) stored" if c["meta_records"] else ""))
    for name, why in d["reread"].items():
        lines.append(f"  read again {name}: {why}")
    for sid, n in d["meta_completed"].items():
        lines.append(f"  session {sid}: {n} missing meta record(s) stored")
    for u in d["unlisted"]:
        lines.append(f"  unlisted {u['session_id']} ({u['raw_log_key'] or 'no raw file recorded'}): {u['why']}")
    for what, why in d["left_out"].items():
        lines.append(f"  not indexed {what}: {why}")
    lines += [f"  {x}" for x in d["meta_problems"]]
    if d["labels_archived"]:
        lines.append(f"  {d['labels_archived']} label(s) of sessions no raw file holds moved to label_dropped")
    lines.append(f"index rebuilt from {d['raw_dir']}: {d['sessions']} session(s)"
                 + ("" if d["changed"] else ", nothing changed"))
    return "\n".join(lines)
