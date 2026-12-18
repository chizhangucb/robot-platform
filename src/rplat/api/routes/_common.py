"""What the screen routes share: the caller's workspace view, the page frame, and turning refusals into answers.

Not a route module (its name starts with ``_``, so discovery skips it).
"""
from __future__ import annotations

from typing import Any, Callable

from fastapi import HTTPException, Request

from rplat.api.auth import Principal


class Missing(KeyError):
    """No such record in this workspace: the same answer as a record that exists elsewhere."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "not found"


def store(request: Request, p: Principal) -> Any:
    """The meta store, limited to the caller's workspace: nothing read through it can cross workspaces."""
    from rplat.store.scope import scoped

    return scoped(request.app.state.platform.meta, p.workspace_id)


def get(st: Any, cls: Any, rid: str, prefix: str) -> Any:
    """A record of this workspace by id, or ``Missing`` (also for an id that is not that kind's)."""
    from rplat.schema import is_id

    rec = st.try_get(cls, rid) if is_id(rid, prefix) else None
    if rec is None:
        raise Missing(f"{cls.record_kind().replace('_', ' ')} {rid} not found")
    return rec


def answer(fn: Callable[[], Any]) -> Any:
    """Run a read or an operation for a route: a missing record is 404, bad input 422, a refusal 409, each with
    the reason. The access check already ran (the route's ``requires``)."""
    from rplat.api.auth import Forbidden, NotFound
    from rplat.slots.base import AuthError

    try:
        return fn()
    except (Missing, NotFound) as e:
        raise HTTPException(404, str(e)) from None
    except Forbidden as e:
        raise HTTPException(403, str(e)) from None
    except AuthError:
        raise HTTPException(401, "login required", headers={"WWW-Authenticate": "Bearer"}) from None
    except Refused as e:
        raise HTTPException(409, str(e)) from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


class Refused(RuntimeError):
    """An operation that did not run (or stopped), with why. 409 over HTTP."""


def frame(request: Request, p: Principal, active: str) -> dict[str, Any]:
    """What every signed-in page shows around its content: the workspace, who you are there, and which screens
    your roles reach (a link you cannot use is not shown; the route checks again either way)."""
    from rplat.schema import Workspace

    ws = store(request, p).try_get(Workspace, p.workspace_id)
    return {"ws": {"id": p.workspace_id, "name": ws.name if ws is not None else p.workspace_id},
            "you": p.to_dict(), "can": frozenset(p.permissions), "active": active}


def round_outcome(st: Any, r: Any) -> str:
    """How the round ended, read from the records: promoted (a promotion names its comparison and checkpoint),
    not promoted, stopped, or still at a step."""
    from rplat.schema import Promotion

    if r.comparison_id and r.checkpoint_id and any(
            x.checkpoint_id == r.checkpoint_id and x.action == "promote"
            for x in st.find(Promotion, station_id=r.station_id) if x.comparison_id == r.comparison_id):
        return "promoted"
    if r.state == "done":
        return "not promoted"
    if r.state == "stopped":
        return "stopped"
    return f"at {r.state}"


#: what a read raises when a stored record has the wrong shape for it (a key missing, a value of another type)
UNREADABLE = (KeyError, TypeError, ValueError, AttributeError, IndexError)


def unreadable(e: BaseException) -> str:
    """Why a record's read broke, for a list row or a page: refused with what broke (file names only)."""
    return f"its records do not read ({type(e).__name__}: {file_names_only(str(e))})"


def file_names_only(text: Any) -> Any:
    """``text`` with every absolute path cut to its file name: a reason the server wrote for itself (a settings
    file, a document it could not write) names the file, never where the server keeps it. Not a string: as is."""
    import re

    if not isinstance(text, str):
        return text
    return re.sub(r"(?<![^\s'\"(=\[])(?:/[^\s:'\"/,;()]+)+/([^\s:'\"/,;()]+)", r"\1", text)


def scrub(value: Any) -> Any:
    """``value`` (a record's data, a list of reasons) with ``file_names_only`` applied to every string in it, keys
    left as they are. For platform-written reasons and records only: a stream topic or a page link is a path too."""
    if isinstance(value, str):
        return file_names_only(value)
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    return value
