"""`rplat storage`: usage against the cap, reconcile with the real bucket, scratch-space expiry."""
from __future__ import annotations

import typer

from rplat.cli import JsonOption, emit, wants_json
from rplat.slots import Unsupported


def _platform():
    from rplat.platform import Platform

    return Platform()


def _human(n: int) -> str:
    if n < 1000:
        return f"{n} B"
    for unit, size in (("GB", 10**9), ("MB", 10**6), ("KB", 10**3)):
        if n >= size:
            return f"{n / size:.2f} {unit}"
    return f"{n} B"


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Blob storage cap and usage.", no_args_is_help=True)

    @grp.command("status")
    def status(ctx: typer.Context, as_json: bool = JsonOption, top: int = typer.Option(5, help="Prefixes to list.")) -> None:
        """Used bytes, the cap, and the largest prefixes."""
        s = _platform().blob.status(top)
        cap = "no cap" if s["cap_bytes"] is None else f"of {_human(s['cap_bytes'])} ({s['percent']}%)"
        lines = [f"used {_human(s['used_bytes'])} {cap}"]
        lines += [f"  {_human(p['bytes']):>10}  {p['prefix']}" for p in s["largest_prefixes"]] or ["  (nothing stored)"]
        emit(s, wants_json(ctx, as_json), "\n".join(lines))

    @grp.command("check")
    def check(ctx: typer.Context, as_json: bool = JsonOption,
              dry_run: bool = typer.Option(False, "--dry-run", help="Report drift without correcting it."),
              force: bool = typer.Option(False, "--force", help="Let the listing win over uploads in flight "
                                         "(clears reservations a crashed process left). Only when nothing is writing.")) -> None:
        """List the real bucket and make the recorded usage match it. Safe while writers are active."""
        r = _platform().blob.reconcile(apply=not dry_run, force=force)
        d = r["drift"]
        text = (f"real {_human(r['real_bytes'])} in {r['objects']} objects; recorded was "
                f"{_human(r['ledger_bytes_before'])} (drift {r['drift_bytes']:+d} B); "
                f"{len(d['missing_from_ledger'])} untracked, {len(d['not_in_bucket'])} gone, "
                f"{len(d['size_differs'])} resized; " + ("corrected" if r["corrected"] else "not changed (dry run)"))
        emit(r, wants_json(ctx, as_json), text)

    @grp.command("lifecycle")
    def lifecycle(ctx: typer.Context, as_json: bool = JsonOption,
                  apply: bool = typer.Option(False, "--apply", help="Set the rules (S3-compatible blob only).")) -> None:
        """Show, or with --apply set, the rules that expire tmp/ and conformance-test/ after 1 day."""
        blob = _platform().blob
        try:
            rules = blob.apply_lifecycle() if apply else blob.get_lifecycle()
        except Unsupported:
            raise typer.BadParameter("this blob adapter has no bucket lifecycle (only S3-compatible blob does)") from None
        except Exception as e:
            if getattr(e, "response", {}).get("Error", {}).get("Code") == "AccessDenied":
                typer.echo("Access denied: this key can read and write objects but not bucket lifecycle. Use an R2 token "
                           "with Admin Read & Write, or set the rules with `wrangler r2 bucket lifecycle add` "
                           "(see docs/runbooks/storage.md).", err=True)
                raise typer.Exit(1) from None
            raise
        emit({"rules": rules}, wants_json(ctx, as_json), "\n".join(
            f"{r.get('ID')}: expire {r.get('Filter', {}).get('Prefix', r.get('Prefix'))} after "
            f"{r.get('Expiration', {}).get('Days')} day(s) [{r.get('Status')}]" for r in rules) or "no lifecycle rules")

    app.add_typer(grp, name="storage")
