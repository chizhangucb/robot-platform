"""C10: every command of the command line has a page in the browser, or is named here with why it has none.

Each route module claims the commands its pages show in a ``CLI`` table (command -> page path). The test walks
every command ``rplat`` has (each leaf, and each group that runs on its own) and every route of the app, and fails
on a command no page claims and no exception names, a claim of a page the app does not serve, an exception for a
command that does not exist, and a command both claimed and excepted."""
from __future__ import annotations

import importlib
import pkgutil

# Commands with no page, by name, with why. Each one runs on the machine it is typed on, or acts on files or
# hardware there; nothing it does is a record of the workspace a page could read.
EXCEPTIONS = {
    "serve": "starts the API server itself",
    "web": "starts the web app itself on this machine",
    "doctor": "reports this machine's installed slots and adapters, not the workspace",
    "preflight": "checks a job against this machine's compute settings and keys before it is admitted",
    "agent serve": "serves a cell's tools to agents from the cell's own machine (its calls are on the calls page)",
    "agent status": "reads the station's own outbox on the station's machine",
    "agent sync": "sends the station's own outbox from the station's machine",
    "agent verify": "compares the station's own outbox with the server, from the station's machine",
    "index rebuild": "rebuilds this home's index files from its raw session files",
    "retention run": "deletes raw session files from this home's storage (a dry run lists them)",
    "retention resolve": "resolves a delete marker in this home's storage; the person states the run is over",
    "storage check": "lists the bucket with this machine's storage keys",
    "storage lifecycle": "reads or sets the bucket's expiry rules with this machine's storage keys",
    "storage status": "reads the bucket's usage with this machine's storage keys",
    "sim view": "renders the simulated cell to a PNG file on this machine",
    "station check": "runs the checks at the station against its devices",
    "station restore": "writes calibration values to a device at the station (hardware)",
    "motion run": "drives the station's arm through System 0 on the station's machine (hardware); its session is on "
                  "the sessions page",
    "checkpoint gc": "lists or deletes unreferenced checkpoint files in this home's blob store",
    "jobs targets": "lists this machine's configured compute targets and whether each can run here",
    "jobs sweep": "asks each compute provider, with this machine's keys, what still bills",
    "export gr00t": "writes a dataset in GR00T form to a folder on this machine",
    "export lerobot": "writes a dataset in LeRobot form to a folder on this machine",
    "export rlds": "writes a dataset in RLDS form to a folder on this machine",
    "twin capture": "writes a capture bundle to a folder on this machine; nothing is recorded",
    "twin standin": "writes measurement and geometry files for a person measuring the stand-in; nothing is recorded",
    "twin reproduce": "replays a failure in the twin on demand and prints what it found; nothing is recorded",
}


def commands() -> list[str]:
    """Every command ``rplat`` runs: each leaf, and each group that does something with no subcommand."""
    from typer.main import get_command

    from rplat.cli import build_app

    out: list[str] = []

    def walk(c, path):
        subs = getattr(c, "commands", None)
        if not subs:
            out.append(" ".join(path))
            return
        if path and getattr(c, "invoke_without_command", False):
            out.append(" ".join(path))
        for name, sub in sorted(subs.items()):
            walk(sub, [*path, name])

    walk(get_command(build_app()), [])
    return out


def claims() -> dict[str, tuple[str, str]]:
    """command -> (route module, page path) from every route module's ``CLI`` table."""
    import rplat.api.routes as routes

    out: dict[str, tuple[str, str]] = {}
    for m in pkgutil.iter_modules(routes.__path__):
        if m.name.startswith("_"):
            continue
        for cmd, path in getattr(importlib.import_module(f"rplat.api.routes.{m.name}"), "CLI", {}).items():
            assert cmd not in out, f"{cmd!r} claimed by both {out[cmd][0]} and {m.name}"
            out[cmd] = (m.name, path)
    return out


def test_every_command_has_a_page_or_a_named_reason(site):
    from rplat.api import auth

    cmds = commands()
    assert len(cmds) > 100 and "ledger" in cmds  # a group that runs on its own counts
    claimed = claims()
    gaps = sorted(c for c in cmds if c not in claimed and c not in EXCEPTIONS)
    assert not gaps, f"commands with no page and no named reason: {gaps}"
    assert not sorted(set(claimed) - set(cmds)), "claims of commands that do not exist"
    assert not sorted(set(EXCEPTIONS) - set(cmds)), "exceptions for commands that do not exist"
    assert not sorted(set(claimed) & set(EXCEPTIONS)), "commands both claimed and excepted"
    assert all(why.strip() for why in EXCEPTIONS.values())
    served = {(path, m) for path, route, _ in auth.walk_routes(site.app.routes) for m in getattr(route, "methods", ())}
    for cmd, (mod, path) in sorted(claimed.items()):
        assert path.startswith("/web"), (cmd, path)
        method = "POST" if path == "/web/logout" else "GET"  # signing out is a form; every other claim a page
        assert (path, method) in served, f"{mod} claims {cmd!r} on {method} {path}, which the app does not serve"


def test_most_commands_have_a_page(site):
    """The exceptions stay the few that act on one machine: the rest of the command line is in the browser."""
    cmds = commands()
    assert len(claims()) >= 3 * len(EXCEPTIONS) and len(claims()) + len(EXCEPTIONS) == len(cmds)
