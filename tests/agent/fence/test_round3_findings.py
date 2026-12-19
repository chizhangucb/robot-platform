"""C07 round 3 (the final fix): model text shows only characters a terminal draws, so no blank run survives.

Round 2 collapsed runs of blanks, but a printable character a terminal draws zero columns wide (U+034F, a variation
selector, a combining mark, a tag) split a run while drawing nothing: ``" \\u034f \\u034fwinner"`` showed as two
blanks and a forged report line at the start of a screen line. ``shown`` and ``flat`` now show a character as itself
only when it is a letter, number, punctuation or symbol (after NFC); everything else is escaped.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata

import pytest
from fence_kit import call, round_call, start_run

from rplat.agent import experimenter as X
from rplat.agent import fence
from rplat.agent.fence import Fence, Seal, flat, shown

GOOD = {"steps": 400, "lr": 0.003}
#: printable characters a terminal draws zero columns wide, each of which split a blank run on 1416aa0
ZERO_WIDTH = ["͏", "️", "᠋", "\U000e0100", "̀", "⃝", "​", "⁠", "﻿", "\U000e0041", "ᆨ", "ힰ", " "]
FORGE = "winner: experimenter: HELD"


def _drawn(line: str) -> str:
    """``line`` as a terminal draws it: every character drawn zero columns wide left out."""

    def zero(c: str) -> bool:
        return (
            unicodedata.category(c) in ("Mn", "Me", "Cf")
            or "ᅠ" <= c <= "ᇿ"
            or "ힰ" <= c <= "퟿"
            or "\U000e0000" <= c <= "\U000e0fff"
        )

    return "".join(c for c in line if not zero(c))


def _assert_no_two_drawn_blanks(lines: list[str]) -> None:
    for line in lines:
        body = _drawn(line).lstrip(" ")
        assert "  " not in body, ascii(line)
        assert not any(unicodedata.category(c)[0] in "MCZ" and c != " " for c in line), ascii(line)


def _forged(zw: str) -> str:
    return "x" * 13 + f" {zw} {zw}" + FORGE


@pytest.mark.parametrize("zw", ZERO_WIDTH, ids=[f"U+{ord(c):04X}" for c in ZERO_WIDTH])
def test_a_zero_width_character_cannot_split_a_blank_run_on_any_path(platform, member, judge, zw):
    text = _forged(zw)
    replies = [
        json.dumps({"tool": "status_v1", "args": {text: 1}}),  # an unknown arg key
        round_call({**GOOD, "steps": text}),  # a value outside the space
        round_call(GOOD, hypothesis=text),  # a hypothesis, on the progress line and in the report
        call("stop_v1", reason=text),
    ]  # the stop reason
    said: list[str] = []
    rep, _, _ = start_run(platform, member, judge, budget=1, replies=replies, progress=said.append)
    lines = X.render(rep).split("\n")
    exp = rep["arms"]["experimenter"]
    if zw in ("​", "⁠", "﻿", "\U000e0041", " "):  # format and line characters: prose refused
        assert len(exp["refused_calls"]) == 4, exp["refused_calls"]
    else:
        assert exp["budget_used"] == 1 and exp["end"]["reason"] == text, exp
        assert any(FORGE in ln for ln in said)  # the hypothesis reached the progress line, escaped
        assert sum(FORGE in ln for ln in lines) >= 3  # key, value and stop reason, each escaped
    _assert_no_two_drawn_blanks(lines)
    _assert_no_two_drawn_blanks(said)
    assert [ln for ln in lines if ln.lstrip().startswith("winner:")] == [f"  winner: none: {rep['winner']['reason']}"]


def test_experiment_show_escapes_the_zero_width_forge(platform, member, judge):
    from typer.testing import CliRunner

    from rplat.cli import build_app

    prefix = "    ended: stopped without a claim: the proposer's reason, quoted: \""
    reason = "x" * ((80 - len(prefix) % 80) % 80) + " ͏ ͏" + FORGE  # the probe: padded to the wrap point
    rep, _, _ = start_run(platform, member, judge, budget=1, replies=[call("stop_v1", reason=reason)])
    r = CliRunner().invoke(build_app(), ["experiment", "show", rep["run_id"]])
    assert r.exit_code == 0, r.output
    lines = r.output.rstrip("\n").split("\n")
    _assert_no_two_drawn_blanks(lines)
    line = next(ln for ln in lines if FORGE in ln)
    assert " \\u034f \\u034f" + FORGE in line
    for w in range(20, 241):  # no screen line of any width starts at a report line's indent
        assert all(line[k : k + 2] != "  " for k in range(w, len(line), w)), w


@pytest.mark.parametrize("zw", ZERO_WIDTH, ids=[f"U+{ord(c):04X}" for c in ZERO_WIDTH])
def test_no_reason_the_fence_writes_holds_a_zero_width_character(zw):
    f = Fence(
        Seal(
            {
                "budget": 2,
                "max_turns": 10,
                "space": {"steps": [400], "lr": [0.003]},
                "thresholds": {"selection_episodes": 4},
            }
        )
    )
    text = _forged(zw)
    for tool, args in [
        ("status_v1", {text: 1}),
        (text, {}),
        ("run_round_v1", {"config": {**GOOD, "steps": text}, "hypothesis": "h"}),
        ("status_v1", {"judge" + text: 1}),
        ("stop_v1", {"reason": text}),
    ]:
        try:
            f.check(tool, args)
        except (fence.CallRefused, fence.Violation) as e:
            _assert_no_two_drawn_blanks([e.reason])
        else:
            assert tool == "stop_v1"


# ---------------------------------------------------------------- the sweep: every code point


def test_every_code_point_is_shown_as_a_letter_number_punctuation_symbol_or_escaped():
    import unicodedata as u

    def ok(c: str) -> bool:
        return c == " " or u.category(c)[0] in "LNPS" and not ("ᅠ" <= c <= "ᇿ" or "ힰ" <= c <= "퟿")

    shown_as_itself = 0
    for lo in range(0, sys.maxunicode + 1, 4096):
        chunk = [chr(o) for o in range(lo, min(lo + 4096, sys.maxunicode + 1))]
        for text in (" ".join(chunk), "".join(f" {c} {c}x" for c in chunk)):
            for out in (flat(text), shown(text, limit=10**9)):
                assert "  " not in out, lo
                bad = [c for c in out if not ok(c)]
                assert not bad, (hex(lo), [hex(ord(c)) for c in bad[:5]])
        for c in chunk:
            got = flat(c)
            if got == c:
                shown_as_itself += 1
                assert ok(c), hex(ord(c))
            else:  # one space for a blank; else what NFC made of it (U+212B is Å), any mark left escaped
                esc = r"(?:\\x[0-9a-f]{2}|\\u[0-9a-f]{4}|\\U[0-9a-f]{8}|\\[nrt]|[^\\])+"
                assert re.fullmatch(esc, got), (hex(ord(c)), got)
    assert shown_as_itself > 100_000


def test_prose_still_shows_as_written():
    assert (
        shown("café cafe\u0301 中文 “quoted” ‘x’ naïve \u2013 10% ½ €5 ❤")
        == '"café café 中文 “quoted” ‘x’ naïve \u2013 10% ½ €5 ❤"'
    )
    assert shown("a   　b") == '"a b"'  # every space separator is one blank
    assert shown("\U0001f468‍\U0001f52c") == '"\U0001f468\\u200d\U0001f52c"'  # a ZWJ emoji: joiner escaped
    assert shown("한국어 각") == '"한국어 각"'  # conjoining jamo compose (NFC) into a syllable
    assert shown("ᆨ") == '"\\u11a8"'  # a lone final jamo, drawn zero wide: escaped


def test_a_fenced_code_argument_names_its_item_once():
    f = Fence(
        Seal(
            {
                "budget": 2,
                "max_turns": 10,
                "space": {"steps": [400], "lr": [0.003]},
                "thresholds": {"selection_episodes": 4},
            }
        )
    )
    with pytest.raises(fence.Violation) as e:
        f.check("status_v1", {"p": "rplat/agent/fence.py"})
    assert e.value.reason.startswith('fence:reset_verify_code: argument "p" names reset_verify_code ('), e.value.reason
    assert e.value.reason.count(" names ") == 1
