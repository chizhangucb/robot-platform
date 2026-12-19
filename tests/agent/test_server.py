"""The tool server: levels, keys, versioned names, the call log, one run at a time, over MCP too."""

from __future__ import annotations

import os
import stat
import threading

import anyio
import pytest

from rplat.agent.permissions import KeyStore, Refused
from rplat.agent.server import TOOLS, CallRefused
from rplat.station.snapshot import LOCAL_WORKSPACE_ID

R2_TOOLS = [n for n, t in TOOLS.items() if t.level == "R2"]


def refused(server, key, tool, args=None) -> CallRefused:
    with pytest.raises(CallRefused) as e:
        server.call(key, tool, args)
    return e.value


# ---- levels


@pytest.mark.parametrize("tool", R2_TOOLS)
def test_an_r0_key_cannot_call_an_r2_tool(server, issue, call_log, tool, monkeypatch):
    ran = []
    monkeypatch.setattr(server.cell, "run", lambda *a, **k: ran.append(1))
    k0 = issue("R0")
    args = {"instruction": "sweep"} if tool == "run_task_v1" else {"skill": "home"}
    e = refused(server, k0, tool, args)
    assert "needs level R2" in e.reason and "R0" in e.reason and ran == []
    start, end = call_log(e.call_id)
    assert start.data["level"] == "R0" and end.data["outcome"] == "refused"


def test_levels_include_the_ones_below(server, issue):
    k1 = issue("R1")
    assert server.call(k1, "cell_status_v1")["cell"]["station"] == "sim6"
    assert server.call(k1, "plan_task_v1", {"instruction": "sweep, then retract"})["plan"] == [
        {"skill": "sweep", "args": {}},
        {"skill": "retract", "args": {}},
    ]
    assert "needs level R2" in refused(server, k1, "run_task_v1", {"instruction": "sweep"}).reason


# ---- keys


def test_bad_keys_are_refused_by_name(server, issue, keys):
    k2 = issue("R2")
    key_id = k2[len("rplat_ak_") :].split(".")[0]
    assert "no agent key" in refused(server, None, "cell_status_v1").reason
    assert "not an rplat agent key" in refused(server, "hunter2", "cell_status_v1").reason
    assert "wrong secret" in refused(server, k2[:-4] + "AAAA", "cell_status_v1").reason
    keys.revoke(key_id)
    assert "revoked" in refused(server, k2, "cell_status_v1").reason


def test_a_key_for_another_station_is_refused(server, issue):
    assert "not this cell" in refused(server, issue("R2", station="sim7"), "cell_status_v1").reason


def test_a_key_file_others_can_read_refuses_every_key(server, issue, keys):
    k = issue("R0")
    os.chmod(keys.path, 0o644)
    assert "0600" in refused(server, k, "cell_status_v1").reason
    os.chmod(keys.path, 0o600)
    assert server.call(k, "cell_status_v1")


@pytest.mark.parametrize("text", ["", "{", '{"version": 2, "keys": []}', '{"version": 1, "keys": [{"x": 1}]}'])
def test_an_unreadable_key_file_refuses_every_key(server, issue, keys, text):
    k = issue("R0")
    keys.path.write_text(text)
    os.chmod(keys.path, 0o600)
    with pytest.raises(CallRefused):
        server.call(k, "cell_status_v1")


def test_keys_are_stored_hashed_with_mode_0600_and_never_logged(server, issue, keys, call_log):
    k = issue("R2")
    secret = k.split(".", 1)[1]
    assert stat.S_IMODE(os.stat(keys.path).st_mode) == 0o600
    assert secret not in keys.path.read_text()
    server.call(k, "cell_status_v1")
    refused(server, k + "x", "cell_status_v1")
    logged = repr([e.data for e in call_log()])
    assert secret not in logged and k not in logged


def test_a_revoke_takes_effect_on_the_next_call_even_from_another_store(server, issue, platform):
    k = issue("R0")
    assert server.call(k, "cell_status_v1")
    KeyStore(platform.home).revoke(k[len("rplat_ak_") :].split(".")[0])  # another process's store
    assert "revoked" in refused(server, k, "cell_status_v1").reason


# ---- versioned names and args


@pytest.mark.parametrize("tool", ["run_task_v2", "run_task", "cell_status_v0", 7])
def test_an_unknown_tool_or_version_is_refused_naming_the_tools(server, issue, tool):
    e = refused(server, issue("R2"), tool)
    assert "no tool" in e.reason and "run_task_v1" in e.reason


@pytest.mark.parametrize(
    "args, why",
    [
        ({}, "required"),
        ({"instruction": " "}, "non-empty"),
        ({"instruction": "x", "plan": []}, "unknown args"),
        ({"instruction": float("nan")}, "plain JSON"),
        ([1], "object"),
    ],
)
def test_bad_args_are_refused(server, issue, args, why):
    assert why in refused(server, issue("R2"), "plan_task_v1", args).reason


# ---- the log


def test_every_call_is_logged_before_and_after(server, issue, call_log):
    k = issue("R1")
    ok = server.call(k, "list_skills_v1")
    no = refused(server, k, "run_skill_v1", {"skill": "home"})
    start, end = call_log(ok["call_id"])
    assert (start.type, end.type) == ("agent_call", "agent_call_end")
    assert start.data["tool"] == "list_skills_v1" and start.data["channel"] == "direct"
    assert end.data["outcome"] == "ok" and end.data["duration_ms"] >= 0
    start, end = call_log(no.call_id)
    assert start.data["args"] == {"skill": "home"} and end.data["outcome"] == "refused"
    assert len(call_log()) == 4


def test_a_call_that_cannot_be_logged_is_refused_and_does_nothing(server, issue, monkeypatch, call_log):
    k = issue("R2")
    ran = []
    monkeypatch.setattr(server.cell, "run", lambda *a, **k: ran.append(1))

    def broken(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(server, "_log", broken)
    e = refused(server, k, "run_task_v1", {"instruction": "sweep"})
    assert "could not be logged" in e.reason and e.call_id is None and ran == []


def test_an_end_record_that_cannot_be_written_is_said_plainly(server, issue, monkeypatch):
    k = issue("R0")
    real = server._log

    def end_fails(type, data, severity="info"):
        if type == "agent_call_end":
            raise OSError("disk full")
        real(type, data, severity)

    monkeypatch.setattr(server, "_log", end_fails)
    e = refused(server, k, "cell_status_v1")
    assert "end record could not be written" in e.reason and e.call_id


# ---- one run at a time


def test_a_second_run_is_refused_while_one_runs(server, issue, monkeypatch, call_log):
    """Deterministic: the first run holds inside the session until the second call has been refused."""
    import rplat.agent.cell as cellmod

    inside, release = threading.Event(), threading.Event()

    def held_session(*a, **kw):
        inside.set()
        assert release.wait(10)
        raise RuntimeError("stand-in session")

    monkeypatch.setattr(cellmod, "run_plan_session", held_session)
    k = issue("R2")
    first: list = []
    t = threading.Thread(target=lambda: first.append(refused(server, k, "run_skill_v1", {"skill": "home"})))
    with __import__("rplat").stop_signals.watching():
        t.start()
        assert inside.wait(10)
        e = refused(server, k, "run_task_v1", {"instruction": "sweep"})
        assert "running another plan" in e.reason
        assert server.call(k, "cell_status_v1")["cell"]["busy"] is True
        release.set()
        t.join(10)
    assert "stand-in session" in first[0].reason
    assert server.cell.busy is False


def test_a_run_off_the_main_thread_with_no_stop_path_is_refused(server, issue):
    k = issue("R2")
    out: list = []
    t = threading.Thread(target=lambda: out.append(refused(server, k, "run_skill_v1", {"skill": "home"})))
    t.start()
    t.join(30)
    assert "no stop path" in out[0].reason and server.cell.busy is False


# ---- real stations


def test_a_cell_on_a_real_robot_is_refused(platform):
    from dataclasses import replace

    from rplat.agent.cell import Cell
    from rplat.station.discovery import SimWiring

    with pytest.raises(Refused, match="not a simulated cell"):
        Cell(platform, wiring=replace(SimWiring(), station="so101"), workspace_id=LOCAL_WORKSPACE_ID)


# ---- over MCP


def test_mcp_client_lists_versioned_tools_and_levels_hold(server, issue, call_log):
    from mcp import Client

    from rplat.agent.server import mcp_server

    k0 = issue("R0")

    async def go():
        async with Client(mcp_server(server, default_key=k0)) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert set(tools) == set(TOOLS)
            assert tools["run_task_v1"].description.startswith("[R2]")
            ok = await c.call_tool("list_skills_v1", {})
            assert not ok.is_error and {s["name"] for s in ok.structured_content["skills"]} >= {"sweep", "retract"}
            no = await c.call_tool("run_task_v1", {"instruction": "sweep"})
            assert no.is_error and "needs level R2" in no.content[0].text

    anyio.run(go)
    assert {e.data["channel"] for e in call_log() if e.type == "agent_call"} == {"mcp"}


def test_a_key_file_that_is_a_link_refuses_every_key(server, issue, keys, tmp_path):
    k = issue("R0")
    real = tmp_path / "elsewhere.json"
    real.write_bytes(keys.path.read_bytes())
    os.chmod(real, 0o600)
    keys.path.unlink()
    keys.path.symlink_to(real)
    assert "cannot read" in refused(server, k, "cell_status_v1").reason


def test_a_key_whose_file_write_fails_is_recorded_as_not_issued(keys, monkeypatch):
    seen = []

    def broken(grants):
        raise OSError("disk full")

    monkeypatch.setattr(keys, "_write", broken)
    with pytest.raises(OSError):
        keys.issue(
            level="R0",
            station="sim6",
            workspace_id=LOCAL_WORKSPACE_ID,
            on_issue=lambda g: seen.append("issued"),
            on_fail=lambda g, e: seen.append(f"failed {e}"),
        )
    assert seen == ["issued", "failed disk full"] and keys.list() == []


def test_a_revoke_whose_file_write_fails_records_that_the_key_is_still_live(server, issue, keys, monkeypatch):
    k = issue("R2")
    key_id = k[len("rplat_ak_") :].split(".")[0]
    seen = []

    def broken(grants):
        raise OSError("disk full")

    monkeypatch.setattr(keys, "_write", broken)
    with pytest.raises(OSError):
        keys.revoke(key_id, on_revoke=lambda g: seen.append("revoked"), on_fail=lambda g, e: seen.append(f"live {e}"))
    assert seen == ["revoked", "live disk full"]
    monkeypatch.undo()
    assert server.call(k, "cell_status_v1")["level"] == "R2"  # honest: it is still live


def test_a_run_whose_result_cannot_be_recorded_still_names_its_session(server, issue, platform, monkeypatch, call_log):
    from rplat import stop_signals
    from rplat.schema import Episode

    real = platform.meta.put

    def put(rec, *a, **kw):
        if getattr(rec, "type", None) == "agent_plan_result":
            raise OSError("disk full")
        return real(rec, *a, **kw)

    monkeypatch.setattr(platform.meta, "put", put)
    with stop_signals.watching():
        e = refused(server, issue("R2"), "run_skill_v1", {"skill": "home"})
    end = call_log(e.call_id)[-1]
    assert end.data["outcome"] == "failed" and "disk full" in e.reason
    assert end.data["session_id"] and end.data["episode_id"] and end.data["session_id"] in e.reason
    assert platform.meta.get(Episode, end.data["episode_id"])


# ---- round 1: every call logged, the MCP layer's refusals included; no path to callers; interrupts end their rows


def _mcp_calls(server, key, calls):
    """Each (tool, args) over the in-process MCP client; the answers, in order."""
    from mcp import Client

    from rplat.agent.server import mcp_server

    out = []

    async def go():
        async with Client(mcp_server(server, default_key=key)) as c:
            for tool, args in calls:
                out.append(await c.call_tool(tool, args))

    anyio.run(go)
    return out


@pytest.mark.parametrize(
    "tool, args, why",
    [
        ("run_task_v2", {"instruction": "sweep"}, "no tool 'run_task_v2'"),
        ("plan_task_v1", {}, "instruction is required"),
        ("plan_task_v1", {"instruction": 5}, "must be a non-empty str"),
        ("run_skill_v1", {"skill": "home", "args": [1]}, "args must be a non-empty dict"),
        ("plan_task_v1", {"instruction": "sweep", "plan": [{"skill": "home"}]}, "unknown args ['plan']"),
        ("cell_status_v1", {"level": "R2"}, "unknown args ['level']"),
    ],
)
def test_calls_the_mcp_layer_would_refuse_or_trim_are_logged_and_refused_by_name(
    server, issue, call_log, tool, args, why
):
    [ans] = _mcp_calls(server, issue("R2"), [(tool, args)])
    assert ans.is_error and why in ans.content[0].text
    rows = call_log()
    starts = [e for e in rows if e.type == "agent_call"]
    ends = [e for e in rows if e.type == "agent_call_end"]
    assert len(starts) == 1 and len(ends) == 1 and starts[0].data["call_id"] == ends[0].data["call_id"]
    assert starts[0].data["tool"] == tool and starts[0].data["channel"] == "mcp"
    assert starts[0].model_dump(mode="json")["data"]["args"] == args  # as it came, nothing trimmed
    assert ends[0].data["outcome"] == "refused" and why in ends[0].data["reason"]
    assert starts[0].data["call_id"] in ans.content[0].text  # the caller can name the logged call


def test_an_extra_arg_never_reaches_a_tool_that_would_have_run(server, issue, monkeypatch):
    ran = []
    monkeypatch.setattr(type(server.cell), "plan", lambda self, instruction: ran.append(instruction) or {})
    [ans] = _mcp_calls(server, issue("R2"), [("plan_task_v1", {"instruction": "sweep", "x": 1})])
    assert ans.is_error and not ran


def test_a_refusal_names_no_file_path_to_the_caller(server, issue, keys, call_log):
    k = issue("R0")
    os.chmod(keys.path, 0o644)
    e = refused(server, k, "cell_status_v1")
    assert str(keys.path) not in e.reason and str(keys.path.parent) not in e.reason
    assert "readable or writable by others" in e.reason
    end = call_log(e.call_id)[-1]
    assert str(keys.path) in end.data["detail"] and str(keys.path) not in end.data["reason"]  # the operator's log
    keys.path.unlink()
    e = refused(server, k, "cell_status_v1")
    assert "no agent keys" in e.reason and str(keys.path) not in e.reason


def test_a_key_for_another_workspace_is_refused_naming_the_workspace(server, keys):
    k = keys.issue(level="R2", station="sim6", workspace_id="wsp_other")[1]
    e = refused(server, k, "cell_status_v1")
    assert "workspace 'wsp_other'" in e.reason and LOCAL_WORKSPACE_ID in e.reason and "station" not in e.reason


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, "session"])
def test_an_interrupted_call_still_gets_its_end_row(server, issue, call_log, monkeypatch, interrupt):
    """Round 1 (Grok, Codex): an interrupt on the tool's thread left a start row with no end row."""
    from types import SimpleNamespace

    from rplat.station.loop import SessionInterrupted

    if interrupt == "session":
        exc: BaseException = SessionInterrupted(
            SimpleNamespace(
                session_id="ses_x",
                path="p",
                file_state="sealed and indexed",
                episodes=[SimpleNamespace(episode_id="epi_y")],
            )
        )
    else:
        exc = KeyboardInterrupt()

    def boom(self, *a, **kw):
        raise exc

    monkeypatch.setattr(type(server.cell), "run", boom)
    with pytest.raises(KeyboardInterrupt):
        server.call(issue("R2"), "run_skill_v1", {"skill": "home"})
    rows = call_log()
    assert [e.type for e in rows] == ["agent_call", "agent_call_end"]
    end = rows[-1].data
    assert end["outcome"] == "interrupted" and type(exc).__name__ in end["reason"]
    if interrupt == "session":
        assert end["session_id"] == "ses_x" and end["episode_id"] == "epi_y"
    assert server.in_flight == 0
