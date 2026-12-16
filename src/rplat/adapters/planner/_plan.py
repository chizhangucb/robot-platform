"""What every planner tier shares: the tool list it may use, the evidence check, and the model planners' prompt and
reply format.

Not an adapter (the name starts with ``_``, so the registry scan skips it). Standard library only at the top.

A plan is refused, never trimmed: a reply that does not parse, names a skill the tools do not list, passes args that
are not a mapping, or runs past ``MAX_STEPS`` raises ``ValueError`` naming why. Dropping the bad step and running the
rest would run a plan nobody made.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

MAX_STEPS = 32  # a plan longer than this is refused: no task on a cell needs it, a looping model does
MAX_REPLY = 64_000  # characters of model reply read at most

SYSTEM = ("You plan robot tasks for one cell. You may only use the skills listed. Reply with one JSON object and "
          "nothing else: {\"steps\": [{\"skill\": <name>, \"args\": {<param>: <value>}, \"note\": <why>}]}. Use an "
          "empty list when no listed skill fits the instruction.")


def tool_names(tools: Sequence[Mapping[str, Any]]) -> list[str]:
    """The names in ``tools``, in order. A tool without a string name, or a name given twice, is refused."""
    names = []
    for t in tools:
        n = t.get("name") if isinstance(t, Mapping) else None
        if not isinstance(n, str) or not n:
            raise ValueError(f"a tool has no name: {t!r}")
        if n in names:
            raise ValueError(f"tool {n!r} is listed twice")
        names.append(n)
    return names


def evidence_check(context: Mapping[str, Any]) -> tuple[bool, str]:
    """Success only on stated evidence: ``context["success"] is True``. Anything else (False, missing, a truthy
    non-bool) is no success, with the reason named."""
    v = context.get("success") if isinstance(context, Mapping) else None
    if v is True:
        return True, "the context states success"
    if v is False:
        return False, "the context states failure"
    if v is None:
        return False, "no evidence of success in the context"
    return False, f"success is {type(v).__name__}, not true or false: not evidence"


def prompt(instruction: str, context: Mapping[str, Any], tools: Sequence[Mapping[str, Any]]) -> str:
    """The user turn a model planner gets: the instruction, the skills (name, description, params) and the context,
    as one JSON object so the reply and the request read the same way."""
    listed = [{"name": t["name"], "description": str(t.get("description", "")),
               "params": [str(p) for p in t.get("params", ())]} for t in tools]
    body = {"instruction": instruction, "skills": listed,
            "context": {k: v for k, v in dict(context or {}).items() if _jsonable(v)}}
    return "Plan this task.\n" + json.dumps(body, sort_keys=True)


def _jsonable(v: Any) -> bool:
    try:
        json.dumps(v)
        return True
    except (TypeError, ValueError):
        return False


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


def parse(reply: str, tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The steps in a model's reply, each ``{"skill", "args", "note"}``, checked against ``tools``. One JSON object,
    optionally inside a single code fence; anything else is refused."""
    if not isinstance(reply, str):
        raise ValueError(f"the planner's reply is {type(reply).__name__}, not text")
    if len(reply) > MAX_REPLY:
        raise ValueError(f"the planner's reply is {len(reply)} characters, more than {MAX_REPLY}")
    text = reply.strip()
    m = _FENCE.match(text)
    if m:
        text = m.group(1)
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ValueError(f"the planner's reply is not one JSON object: {e}") from None
    if not isinstance(data, dict) or set(data) != {"steps"} or not isinstance(data["steps"], list):
        raise ValueError("the planner's reply must be {\"steps\": [...]} and nothing else")
    return check_steps(data["steps"], tools)


def check_steps(steps: Sequence[Any], tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every step names a listed tool, passes a mapping of args with string keys, and the plan is at most
    ``MAX_STEPS`` long. Refused whole on the first fault."""
    names = set(tool_names(tools))
    if len(steps) > MAX_STEPS:
        raise ValueError(f"the plan has {len(steps)} steps, more than {MAX_STEPS}")
    out = []
    for i, s in enumerate(steps):
        if not isinstance(s, Mapping):
            raise ValueError(f"step {i} is not an object")
        extra = set(s) - {"skill", "args", "note"}
        if extra:
            raise ValueError(f"step {i} has unknown keys {sorted(extra)}")
        skill, args, note = s.get("skill"), s.get("args", {}), s.get("note", "")
        if not isinstance(skill, str) or skill not in names:
            raise ValueError(f"step {i} names {skill!r}, which is not a listed skill ({sorted(names)})")
        if not isinstance(args, Mapping) or not all(isinstance(k, str) for k in args):
            raise ValueError(f"step {i}: args must be an object with string keys")
        if not isinstance(note, str):
            raise ValueError(f"step {i}: note must be text")
        out.append({"skill": skill, "args": dict(args), "note": note})
    return out


def mentions(instruction: str, words: Sequence[str]) -> int | None:
    """Where the first of ``words`` appears in ``instruction`` as a whole word or phrase (case ignored), or None.
    Underscores in a word match a space or an underscore."""
    best = None
    for w in words:
        if not isinstance(w, str) or not w.strip():
            continue
        pat = r"(?<![a-z0-9])" + r"[ _]".join(re.escape(p) for p in w.strip().lower().split("_")) + r"(?![a-z0-9])"
        m = re.search(pat, instruction.lower())
        if m and (best is None or m.start() < best):
            best = m.start()
    return best
