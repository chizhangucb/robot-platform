"""The cell tool server: a fixed, versioned verb set for agents, on its own logged channel (ADR 0020).

Agents reach a cell only through these tools, never through the station's own commands. Each tool has a versioned
name (``run_task_v1``); a name the server does not serve, an older or newer version included, is refused naming the
tools it does serve, never mapped to the nearest one. Each tool states the level it needs (``R0`` to ``R2``,
``rplat.agent.permissions``):

- ``cell_status_v1`` (R0): the cell, its planner and whether a run is going.
- ``list_skills_v1`` (R0): the skills, with their params.
- ``plan_task_v1`` (R1): the planner's plan for an instruction, checked against the skills. Nothing moves.
- ``run_task_v1`` (R2): plan an instruction and run the plan: one recorded episode on the simulated station.
- ``run_skill_v1`` (R2): run one skill the agent chose. The episode names the agent's key as its planner.

Every call is logged before anything else happens: an ``agent_call`` event (the tool, the key id, the level, the
args, the channel) and, once it is answered, an ``agent_call_end`` event (allowed or refused, the reason, how long
it took, the session and episode it made). A call whose first record cannot be written is refused and does nothing.
A refused call is logged like any other, one the MCP layer refuses before any tool runs included (``_CallLog``), and
an interrupted one gets its end record too, naming the session it made. Keys are never logged: a presented key that
is not a valid one is logged as a short one-way fingerprint. A refusal never shows the caller a file path.

The core (``CellToolServer``) does not know the transport; ``mcp_server`` puts it behind the Model Context Protocol
(stdio or streamable HTTP). Over HTTP the key comes in the ``Authorization: Bearer`` header of each request; over
stdio the key is the one the serving process was started with (``RPLAT_AGENT_KEY``), since one client owns the pipe.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from mcp.server.mcpserver import Context  # module level: the MCP tools' annotations name it

from rplat.agent.permissions import LEVELS, Grant, KeyStore, Refused, allows, fingerprint

TOOL_SERVER_VERSION = "1"
MAX_ARGS_BYTES = 16_384
MAX_INSTRUCTION = 2_000
CHANNEL_EVENT = "agent_call"
CHANNEL_END_EVENT = "agent_call_end"
log = logging.getLogger("rplat.agent.server")


def _made(run: Any) -> dict[str, Any] | None:
    """The session and episode a run made, for a call's end row."""
    if run is None:
        return None
    return {"session_id": run.session.session_id, "episode_id": run.episode.episode_id if run.episode else None}


@dataclass(frozen=True)
class Tool:
    name: str
    level: str
    description: str
    params: Mapping[str, tuple[type, bool]]  # name -> (type, required)


TOOLS: dict[str, Tool] = {t.name: t for t in (
    Tool("cell_status_v1", "R0", "The cell: its station, planner, skills adapter, and whether a run is going.", {}),
    Tool("list_skills_v1", "R0", "The cell's skills: name, description and params.", {}),
    Tool("plan_task_v1", "R1", "The planner's plan for an instruction, checked against the cell's skills. Nothing "
         "moves.", {"instruction": (str, True)}),
    Tool("run_task_v1", "R2", "Plan an instruction and run the plan on the simulated station as one recorded "
         "episode. Returns each skill's result, the outcome and the session.", {"instruction": (str, True)}),
    Tool("run_skill_v1", "R2", "Run one skill with its args on the simulated station as one recorded episode.",
         {"skill": (str, True), "args": (dict, False)}),
)}
assert all(t.level in LEVELS for t in TOOLS.values())


class CallRefused(Refused):
    """A refused call, with the call id it was logged under."""

    def __init__(self, reason: str, call_id: str | None):
        super().__init__(reason)
        self.reason, self.call_id = reason, call_id


def _check_args(tool: Tool, args: Any) -> dict[str, Any]:
    if args is None:
        args = {}
    if not isinstance(args, Mapping):
        raise Refused(f"{tool.name}: args must be an object")
    unknown = sorted(set(map(str, args)) - set(tool.params))
    if unknown:
        raise Refused(f"{tool.name}: unknown args {unknown}; takes {sorted(tool.params) or 'none'}")
    out = {}
    for name, (kind, required) in tool.params.items():
        if name not in args or args[name] is None:
            if required:
                raise Refused(f"{tool.name}: {name} is required")
            continue
        v = args[name]
        if not isinstance(v, kind) or (kind is str and not v.strip()):
            raise Refused(f"{tool.name}: {name} must be a non-empty {kind.__name__}")
        out[name] = v
    if len(out.get("instruction", "")) > MAX_INSTRUCTION:
        raise Refused(f"{tool.name}: instruction longer than {MAX_INSTRUCTION} characters")
    return out


def _jsonable(args: Any) -> str:
    try:
        text = json.dumps(args, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        raise Refused("args must be plain JSON (no NaN or infinity)") from None
    if len(text.encode()) > MAX_ARGS_BYTES:
        raise Refused(f"args are larger than {MAX_ARGS_BYTES} bytes")
    return text


class CellToolServer:
    """The verb set over one cell. Thread-safe: the cell itself runs one plan at a time."""

    def __init__(self, cell: Any, keys: KeyStore, *, clock_ns: Callable[[], int] = time.perf_counter_ns):
        self.cell, self.keys, self.clock_ns = cell, keys, clock_ns
        self.meta = cell.platform.meta
        self._count = threading.Lock()
        self.in_flight = 0  # calls started and not yet answered (a serve's stop waits for them)
        #: True once the serve is stopping (a stop signal came): every call from then on is refused, logged
        self.closing: Callable[[], bool] = lambda: False

    def tools(self) -> list[dict[str, Any]]:
        return [{"name": t.name, "level": t.level, "description": t.description,
                 "params": {n: {"type": k.__name__, "required": r} for n, (k, r) in t.params.items()}}
                for t in TOOLS.values()]

    # ---- the log ----

    def _log(self, type: str, data: dict[str, Any], severity: str = "info") -> None:
        from rplat.schema import Event

        self.meta.put(Event(workspace_id=self.cell.workspace_id, station_id=self.cell.station_id, type=type,
                            severity=severity, data=data))

    # ---- one call ----

    def call(self, key: Any, tool: Any, args: Any = None, *, channel: str = "direct",
             refused: str | None = None) -> dict[str, Any]:
        """Run one tool call for ``key``: logged, checked, then run. Returns the tool's result with the call id;
        raises ``CallRefused`` (the reason, the call id) for a call that was refused or failed. ``refused``: the
        transport already refused it (its reason, used when no check here names one first): logged, never run.
        A call that got its ``agent_call`` row gets its ``agent_call_end`` row on every path, an interrupt (Ctrl-C,
        a stopped session) included: logged as interrupted, naming the session it made, then raised."""
        with self._count:
            self.in_flight += 1
        try:
            return self._call(key, tool, args, channel, refused)
        finally:
            with self._count:
                self.in_flight -= 1

    def _call(self, key: Any, tool: Any, args: Any, channel: str, refused: str | None) -> dict[str, Any]:
        t0 = self.clock_ns()
        call_id = f"call_{uuid.uuid4().hex[:16]}"
        grant: Grant | None = None
        why: str | None = None
        detail: str | None = None
        try:
            grant = self.keys.check(key)
        except Refused as e:
            why, detail = str(e), e.detail
        try:
            args_text = _jsonable(args if args is not None else {})
            logged_args: Any = json.loads(args_text)
        except Refused as e:
            why, logged_args = why or str(e), {"unreadable": True}
        name = tool if isinstance(tool, str) else repr(tool)
        start = {"call_id": call_id, "tool": name[:200], "channel": channel,
                 "key_id": grant.key_id if grant else None,
                 "key_fingerprint": None if grant else fingerprint(key),
                 "level": grant.level if grant else None, "args": logged_args,
                 "tool_server_version": TOOL_SERVER_VERSION}
        try:
            self._log(CHANNEL_EVENT, start)
        except Exception as e:  # noqa: BLE001 - nothing runs unlogged
            raise CallRefused(f"the call could not be logged, so it was not run: {type(e).__name__}: {e}",
                              None) from None
        if detail is not None:
            log.warning("agent call %s refused: %s (%s)", call_id, why, detail)
        result: dict[str, Any] | None = None
        try:
            if why is not None:
                raise Refused(why)
            if self.closing():
                raise Refused("the cell tool server is stopping (a stop signal came): it takes no new call")
            spec = TOOLS.get(tool) if isinstance(tool, str) else None
            if spec is None:
                raise Refused(f"no tool {name[:200]!r} at this cell (tool server v{TOOL_SERVER_VERSION}); tools: "
                              f"{', '.join(TOOLS)}")
            assert grant is not None
            if grant.workspace_id != self.cell.workspace_id:
                raise Refused(f"key {grant.key_id} is for workspace {grant.workspace_id!r}, not this cell's "
                              f"({self.cell.workspace_id!r})")
            if grant.station != self.cell.wiring.station:
                raise Refused(f"key {grant.key_id} is for station {grant.station!r}, not this cell "
                              f"({self.cell.wiring.station!r})")
            if not allows(grant.level, spec.level):
                raise Refused(f"{spec.name} needs level {spec.level}; key {grant.key_id} has {grant.level}")
            checked = _check_args(spec, args)
            if refused is not None:
                raise Refused(refused)
            result = getattr(self, f"_do_{spec.name}")(grant, **checked)
        except Exception as e:  # noqa: BLE001 - every failure is an answered, logged refusal
            is_refusal = isinstance(e, Refused)
            reason = str(e) if is_refusal or isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
            made = _made(getattr(e, "run", None))  # a run that happened, even if recording its result failed
            self._end(call_id, name, t0, "refused" if is_refusal else "failed", reason, made, detail)
            raise CallRefused(reason + (f" (session {made['session_id']}, episode {made['episode_id']})"
                                        if made else ""), call_id) from None
        except BaseException as e:  # Ctrl-C, a stopped session: the end row first, then the interrupt goes on
            res = getattr(e, "result", None)  # SessionInterrupted carries the session it sealed
            made = None if res is None else {"session_id": getattr(res, "session_id", None),
                                             "episode_id": next((r.episode_id for r in getattr(res, "episodes", ())
                                                                 if getattr(r, "episode_id", None)), None)}
            with contextlib.suppress(Exception):  # an end row that cannot be written must not swallow the stop
                self._end(call_id, name, t0, "interrupted", f"{type(e).__name__}: {e}".rstrip(": "), made)
            raise
        self._end(call_id, name, t0, "ok", None, result)
        return {"call_id": call_id, **result}

    def _end(self, call_id: str, tool: str, t0: int, outcome: str, reason: str | None,
             result: dict[str, Any] | None, detail: str | None = None) -> None:
        ms = (self.clock_ns() - t0) / 1e6
        data = {"call_id": call_id, "tool": tool[:200], "outcome": outcome, "reason": reason,
                "duration_ms": round(ms, 3) if math.isfinite(ms) else None}
        if detail is not None:  # the operator's log, never the caller's answer
            data["detail"] = detail
        if result is not None:
            data.update({k: result[k] for k in ("session_id", "episode_id", "completed", "outcome_of_episode")
                         if k in result})
        try:
            self._log(CHANNEL_END_EVENT, data, "info" if outcome == "ok" else "warn")
        except Exception as e:  # noqa: BLE001 - the call has run: say plainly its end record is missing
            raise CallRefused(f"the call was answered ({outcome}{f': {reason}' if reason else ''}; logged as "
                              f"{call_id}) but its end record could not be written: {type(e).__name__}: {e}",
                              call_id) from None

    # ---- the tools ----

    def _do_cell_status_v1(self, grant: Grant) -> dict[str, Any]:
        return {"cell": self.cell.status(), "level": grant.level}

    def _do_list_skills_v1(self, grant: Grant) -> dict[str, Any]:
        return {"skills": self.cell.skills()}

    def _do_plan_task_v1(self, grant: Grant, instruction: str) -> dict[str, Any]:
        return self.cell.plan(instruction)

    def _run_result(self, run: Any) -> dict[str, Any]:
        out = run.to_dict()
        out["outcome_of_episode"] = out.pop("outcome")
        return out

    def _do_run_task_v1(self, grant: Grant, instruction: str) -> dict[str, Any]:
        planned = self.cell.plan(instruction)
        run = self.cell.run(planned["plan"], instruction=instruction)
        return {**self._run_result(run), "notes": planned["notes"]}

    def _do_run_skill_v1(self, grant: Grant, skill: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        plan = [{"skill": skill, "args": dict(args or {})}]
        run = self.cell.run(plan, instruction=f"run skill {skill}", planner_record=self.cell.agent_planner(grant))
        return self._run_result(run)


# ---------------------------------------------------------------- MCP


#: the raw ``tools/call`` request a call came in as, for the tool wrapper on its worker thread (``_CallLog``)
_RAW: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("rplat_agent_raw_call", default=None)


def _key_of(request: Any, default_key: str | None) -> str | None:
    """The key a request brings: the ``Authorization: Bearer`` header over HTTP, else the serve's own key."""
    headers = getattr(request, "headers", None)
    if headers is not None:
        auth = headers.get("authorization") or ""
        scheme, _, token = auth.partition(" ")
        return token.strip() if scheme.lower() == "bearer" and token.strip() else None
    return default_key


class _CallLog:
    """MCP middleware: every ``tools/call`` is logged, the ones the MCP layer refuses before a tool runs included
    (an unknown or renamed tool, args that are not an object, a wrong type). It runs before the MCP layer checks
    anything and hands the tool the raw arguments, so the core checks them itself (an unknown key is refused,
    never dropped). A call the MCP layer answers without reaching the tool is logged after, with its reason."""

    def __init__(self, core: CellToolServer, default_key: str | None):
        self.core, self.default_key = core, default_key

    async def __call__(self, ctx: Any, call_next: Any) -> Any:
        if ctx.method != "tools/call" or ctx.request_id is None:
            return await call_next(ctx)
        params = ctx.params
        raw = {"name": params.get("name") if isinstance(params, Mapping) else None,
               "arguments": params.get("arguments") if isinstance(params, Mapping) else params,
               "logged": False}
        token = _RAW.set(raw)
        try:
            try:
                out = await call_next(ctx)
            except BaseException as e:
                if not raw["logged"]:
                    why = getattr(getattr(e, "error", None), "message", None) or type(e).__name__
                    await self._refused(ctx, raw, f"the MCP layer refused the request: {why}")
                raise
            if not raw["logged"]:
                text = " ".join(c.get("text", "") for c in out.get("content", ()) if isinstance(c, Mapping)) \
                    if isinstance(out, Mapping) else ""
                got = await self._refused(ctx, raw, f"the MCP layer answered without running it: {text or 'no reason'}")
                if got is not None and isinstance(out, Mapping):  # the caller reads the logged reason and call id
                    out = {**out, "content": [{"type": "text", "text": f"refused ({got.call_id}): {got.reason}"}]}
            return out
        finally:
            _RAW.reset(token)

    async def _refused(self, ctx: Any, raw: dict[str, Any], why: str) -> CallRefused | None:
        """Log a call the MCP layer refused: its start row and its end row, with the most precise reason (the
        core's own checks first, then the MCP layer's). Returns the refusal (None if, against every check, it
        would have run: it never runs here)."""
        import anyio

        def log_it() -> CallRefused | None:
            try:
                self.core.call(_key_of(ctx.request, self.default_key), raw["name"], raw["arguments"],
                               channel="mcp", refused=why)
            except CallRefused as e:
                return e
            return None

        return await anyio.to_thread.run_sync(log_it)


def mcp_server(core: CellToolServer, *, default_key: str | None = None) -> Any:
    """The core behind an MCP server. ``default_key`` is the key of a single-client transport (stdio, in process);
    leave it None over HTTP, where each request brings its own key."""
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    srv = MCPServer(name=f"rplat-cell-{core.cell.wiring.station}", version=TOOL_SERVER_VERSION,
                    instructions="rplat cell tools. Each tool states the level (R0 observe, R1 plan, R2 act) its "
                                 "key needs; every call is logged.", middleware=[_CallLog(core, default_key)])

    def call(ctx: Context, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        raw = _RAW.get()
        if raw is not None:  # the call as it came, not as the MCP layer read it: unknown keys are refused here
            raw["logged"] = True
            args = raw["arguments"]
        try:
            return core.call(_key_of(ctx.request_context.request, default_key), tool, args, channel="mcp")
        except CallRefused as e:
            raise ToolError(f"refused{f' ({e.call_id})' if e.call_id else ''}: {e.reason}") from None

    def cell_status_v1(ctx: Context) -> dict[str, Any]:
        return call(ctx, "cell_status_v1", {})

    def list_skills_v1(ctx: Context) -> dict[str, Any]:
        return call(ctx, "list_skills_v1", {})

    def plan_task_v1(instruction: str, ctx: Context) -> dict[str, Any]:
        return call(ctx, "plan_task_v1", {"instruction": instruction})

    def run_task_v1(instruction: str, ctx: Context) -> dict[str, Any]:
        return call(ctx, "run_task_v1", {"instruction": instruction})

    def run_skill_v1(skill: str, ctx: Context, args: dict[str, Any] | None = None) -> dict[str, Any]:
        return call(ctx, "run_skill_v1", {"skill": skill, "args": args})

    for fn in (cell_status_v1, list_skills_v1, plan_task_v1, run_task_v1, run_skill_v1):
        t = TOOLS[fn.__name__]
        srv.add_tool(fn, name=t.name, description=f"[{t.level}] {t.description}", structured_output=True)
    return srv
