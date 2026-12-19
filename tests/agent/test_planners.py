"""Planner tiers: none, rule, fake_llm, and the real model adapters (frontier, local_vlm) with stand-ins."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from rplat import slots

TOOLS = [
    {"name": "sweep", "description": "sweep it", "params": []},
    {"name": "retract", "description": "lift and rest", "params": []},
    {"name": "move_to", "description": "go there", "params": ["target"]},
]


def names(steps):
    return [s.skill for s in steps]


# ---- none


def test_none_runs_every_skill_in_order_or_its_sequence():
    p = slots.create("planner", "none")
    assert p.tier == "none"
    assert names(p.plan("anything", {}, TOOLS)) == ["sweep", "retract", "move_to"]
    assert p.plan("anything", {}, []) == []
    q = slots.create("planner", "none", sequence=["retract", {"skill": "sweep", "args": {}}])
    assert names(q.plan("x", {}, TOOLS)) == ["retract", "sweep"]


def test_none_refuses_a_sequence_skill_the_cell_does_not_have():
    q = slots.create("planner", "none", sequence=["dance"])
    with pytest.raises(ValueError, match="dance"):
        q.plan("x", {}, TOOLS)


# ---- rule


def test_rule_orders_by_where_the_instruction_names_each_skill():
    p = slots.create("planner", "rule")
    assert names(p.plan("retract first, then sweep", {}, TOOLS)) == ["retract", "sweep"]
    assert names(p.plan("sweep the ball into the tray, then retract", {}, TOOLS)) == ["sweep", "retract"]


def test_rule_finds_nothing_rather_than_guessing():
    p = slots.create("planner", "rule")
    assert p.plan("make coffee", {}, TOOLS) == []
    assert p.plan("sweeping", {}, TOOLS) == []  # whole words only


def test_rule_with_configured_words_and_each_skill_once():
    p = slots.create(
        "planner", "rule", rules=[{"skill": "sweep", "when": ["push the ball"]}, {"skill": "retract", "when": "lift"}]
    )
    steps = p.plan("push the ball over, lift, then push the ball again", {}, TOOLS)
    assert names(steps) == ["sweep", "retract"]
    assert "push the ball" in steps[0].note


def test_rule_refuses_a_rule_for_a_skill_not_listed():
    p = slots.create("planner", "rule", rules=[{"skill": "dance", "when": "dance"}])
    with pytest.raises(ValueError, match="dance"):
        p.plan("dance now", {}, TOOLS)


@pytest.mark.parametrize(
    "ctx, ok",
    [
        ({"success": True}, True),
        ({"success": False}, False),
        ({}, False),
        ({"success": None}, False),
        ({"success": "yes"}, False),
    ],
)
def test_check_believes_only_stated_success(ctx, ok):
    for name in ("none", "rule"):
        got, why = slots.create("planner", name).check("x", ctx)
        assert got is ok and why


# ---- fake_llm and the reply parser every model tier shares


def test_fake_llm_plans_from_the_instruction_and_records_its_prompt():
    p = slots.create("planner", "fake_llm")
    assert names(p.plan("retract, then sweep", {"station": "sim6"}, TOOLS)) == ["retract", "sweep"]
    system, prompt = p.prompts[-1]
    assert "JSON" in system and "sweep" in prompt and "sim6" in prompt


@pytest.mark.parametrize(
    "reply, why",
    [
        ("not json", "JSON"),
        ('{"steps": [{"skill": "dance"}]}', "dance"),
        ('{"steps": [{"skill": "sweep", "args": {}, "extra": 1}]}', "extra"),
        ('{"steps": [], "also": 1}', "steps"),
        ('{"steps": [{"skill": "sweep", "args": [1]}]}', "args"),
        ('[{"skill": "sweep"}]', "steps"),
    ],
)
def test_a_model_reply_that_is_not_a_clean_plan_is_refused_whole(reply, why):
    p = slots.create("planner", "fake_llm", replies=[reply])
    with pytest.raises(ValueError, match=why):
        p.plan("sweep", {}, TOOLS)


def test_a_fenced_reply_is_read_and_running_out_of_replies_is_refused():
    p = slots.create("planner", "fake_llm", replies=['```json\n{"steps": [{"skill": "sweep", "args": {}}]}\n```'])
    assert names(p.plan("x", {}, TOOLS)) == ["sweep"]
    with pytest.raises(RuntimeError, match="no scripted reply left"):
        p.plan("x", {}, TOOLS)


def test_too_many_steps_is_refused():
    from rplat.adapters.planner._plan import MAX_STEPS

    reply = json.dumps({"steps": [{"skill": "sweep", "args": {}}] * (MAX_STEPS + 1)})
    with pytest.raises(ValueError, match="steps"):
        slots.create("planner", "fake_llm", replies=[reply]).plan("x", {}, TOOLS)


# ---- real model adapters: skip naming the key, and read what comes back honestly


@pytest.mark.parametrize("name, env", [("frontier", "ANTHROPIC_API_KEY"), ("local_vlm", "RPLAT_LOCAL_VLM_URL")])
def test_real_model_adapters_are_unavailable_naming_their_key(name, env, monkeypatch, platform):
    from rplat.agent.cell import Cell
    from rplat.agent.permissions import Refused
    from rplat.station.discovery import SimWiring
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    monkeypatch.delenv(env, raising=False)
    found = {n: (ok, why) for n, _, ok, why in slots.iter_available("planner")}
    assert found[name][0] is False and env in found[name][1]
    with pytest.raises(Refused, match=env):
        Cell(platform, wiring=SimWiring(), workspace_id=LOCAL_WORKSPACE_ID, planner=name, allow_fakes=True)


class _Messages:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def create(self, **kw):
        self.calls.append(kw)
        return self.reply


def _frontier(reply):
    from rplat.adapters.planner.frontier import FrontierPlanner

    msgs = _Messages(reply)
    return FrontierPlanner(client=SimpleNamespace(beta=SimpleNamespace(messages=msgs))), msgs


def test_frontier_plans_through_the_model_with_the_fallback_on():
    text = json.dumps({"steps": [{"skill": "sweep", "args": {}}, {"skill": "retract", "args": {}}]})
    p, msgs = _frontier(SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)]))
    assert names(p.plan("sweep then retract", {}, TOOLS)) == ["sweep", "retract"]
    kw = msgs.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in kw["betas"] and kw["output_config"] == {"effort": "low"}
    assert "thinking" not in kw and "temperature" not in kw


@pytest.mark.parametrize(
    "reply, why",
    [
        (
            SimpleNamespace(stop_reason="refusal", stop_details=SimpleNamespace(category="cyber"), content=[]),
            "declined",
        ),
        (SimpleNamespace(stop_reason="max_tokens", content=[SimpleNamespace(type="text", text="{")]), "max_tokens"),
        (SimpleNamespace(stop_reason="end_turn", content=[]), "no text"),
    ],
)
def test_frontier_refuses_a_reply_it_cannot_trust(reply, why):
    p, _ = _frontier(reply)
    with pytest.raises(RuntimeError, match=why):
        p.plan("sweep", {}, TOOLS)


def test_frontier_refuses_providers_and_efforts_it_does_not_build():
    from rplat.adapters.planner.frontier import FrontierPlanner

    with pytest.raises(ValueError, match="openai"):
        FrontierPlanner(provider="openai")
    with pytest.raises(ValueError, match="effort"):
        FrontierPlanner(effort="extreme")


def test_local_vlm_reads_a_chat_completion_and_refuses_anything_else(monkeypatch):
    import httpx

    from rplat.adapters.planner.local_vlm import LocalVLMPlanner

    seen = {}

    def post(url, **kw):
        seen.update(url=url, **kw)
        return answer

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("RPLAT_LOCAL_VLM_KEY", "k")
    p = LocalVLMPlanner(url="http://127.0.0.1:20399/v1", model="m")
    text = json.dumps({"steps": [{"skill": "retract", "args": {}}]})
    answer = httpx.Response(200, json={"choices": [{"message": {"content": text}}]})
    assert names(p.plan("retract", {}, TOOLS)) == ["retract"]
    assert seen["url"] == "http://127.0.0.1:20399/v1/chat/completions"
    assert seen["headers"]["authorization"] == "Bearer k" and seen["json"]["model"] == "m"
    answer = httpx.Response(500, json={})
    with pytest.raises(RuntimeError, match="500"):
        p.plan("retract", {}, TOOLS)
    answer = httpx.Response(200, json={"choices": []})
    with pytest.raises(RuntimeError, match="chat completion"):
        p.plan("retract", {}, TOOLS)
    with pytest.raises(ValueError, match="RPLAT_LOCAL_VLM_URL"):
        LocalVLMPlanner(url="gpu-box:8000")
