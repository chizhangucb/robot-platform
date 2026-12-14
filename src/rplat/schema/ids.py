"""Ids per ADR 0009: a type prefix, an underscore, 16 lowercase Crockford base32 characters (80 bits).

Random ids are made anywhere, offline included. Ids rebuilt from a raw file are derived: the first 80 bits of
a sha256 over their source parts, so a rebuild gives the same ids. Ids are opaque: nothing parses the body, and
access checks read a record's ``workspace_id`` field, never its id.
"""
from __future__ import annotations

import hashlib
import operator
import re
import secrets

ID_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"
ID_BODY_LEN = 16
ID_BITS = ID_BODY_LEN * 5
_BODY = "[0-9a-hjkmnp-tv-z]{16}"

# One prefix per record type, never reused. Keys are record kinds (``Record.KIND``).
PREFIXES: dict[str, str] = {
    # people and access
    "workspace": "ws",
    "member": "mem",
    "role": "role",
    # places and hardware
    "site": "site",
    "station": "sta",
    "station_snapshot": "snap",
    "template": "tpl",
    "twin": "tw",
    # work and data
    "task": "task",
    "session": "ses",
    "episode": "ep",
    "stream": "strm",
    "event": "ev",
    "takeover": "tko",
    "dataset_revision": "ds",
    "derivation": "drv",
    "held_out_set": "ho",
    # models and improvement
    "norm_stats": "ns",
    "checkpoint": "ck",
    "recipe": "rcp",
    "training_job": "job",
    "policy_call": "pc",
    "planner_config": "plc",
    "round": "rnd",
    "promotion": "pro",
    "rollout": "ro",
    "experiment": "exp",
    # measuring
    "trial_plan": "tp",
    "trial": "tr",
    "comparison": "cmp",
    "judge": "jdg",
    # safety and operations
    "start_token": "tok",
    "exception": "exc",
    "cost_entry": "cost",
    "feature_status": "fs",
}

_KNOWN = frozenset(PREFIXES.values())
assert len(_KNOWN) == len(PREFIXES), "an id prefix is used twice"
assert all(re.fullmatch(r"[a-z]{2,4}", p) for p in _KNOWN), "id prefixes are 2 to 4 lowercase letters"

# Any id of a known type. An unknown prefix is refused.
ID_PATTERN = rf"^(?:{'|'.join(sorted(_KNOWN))})_{_BODY}$"
_ID_RE = re.compile(ID_PATTERN)


def id_pattern(prefix: str) -> str:
    """Regex for ids of one type, for pydantic ``pattern`` constraints."""
    return rf"^{prefix}_{_BODY}$"


def _encode(n: int) -> str:
    out = []
    for _ in range(ID_BODY_LEN):
        out.append(ID_ALPHABET[n & 31])
        n >>= 5
    return "".join(reversed(out))


def _check_prefix(prefix: str) -> None:
    if prefix not in _KNOWN:
        raise ValueError(f"unknown id prefix {prefix!r}: add it to rplat.schema.ids.PREFIXES")


def new_id(prefix: str) -> str:
    """A fresh random id, for example ``ep_3f9k2m7q8x1d4c6v``."""
    _check_prefix(prefix)
    return f"{prefix}_{_encode(secrets.randbits(ID_BITS))}"


def derived_id(prefix: str, *parts: str) -> str:
    """A repeatable id: the first 80 bits of sha256 over ``parts`` joined by NUL bytes. Parts hold no NUL."""
    _check_prefix(prefix)
    if any("\x00" in p for p in parts):
        raise ValueError("derived id parts cannot contain a NUL byte")
    digest = hashlib.sha256("\x00".join(parts).encode("utf-8")).digest()
    return f"{prefix}_{_encode(int.from_bytes(digest[:10], 'big'))}"


def event_id(session_id: str, topic: str, sequence: int) -> str:
    """Event id rebuilt from a raw session file (ADR 0007): session id, topic and MCAP ``sequence``."""
    if isinstance(sequence, bool):
        raise ValueError("sequence is an integer, not a bool")
    seq = operator.index(sequence)
    if seq < 0:
        raise ValueError("sequence is never negative")
    return derived_id("ev", session_id, topic, str(seq))


def stream_id(session_id: str, topic: str) -> str:
    """Stream id rebuilt from a raw session file: session id and topic, one stream per topic."""
    return derived_id("strm", session_id, topic)


def is_id(value: object, prefix: str | None = None) -> bool:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        return False
    return prefix is None or value.split("_", 1)[0] == prefix
