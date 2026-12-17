"""The fence: what an Experimenter can never change, enforced here in the operation layer, never left to the agent.

Six things are inside the fence (``FENCED``, GLOSSARY "Fence"):

- ``held_out_set``: the held-out initial conditions a claimed gain is re-run on, and the selection set rounds are
  scored on. The agent never sees the held-out seeds and no tool reads or writes either set.
- ``judge``: who decides an episode's outcome, and with what weight. Sealed by id and digest; a judge whose verdicts
  do not count (``rplat.eval.judge_validation.standing``) is refused before anything runs.
- ``threshold``: the comparison's minimum effect and alpha, the pairs a re-run plans, the selection episodes and the
  episode length.
- ``safety_limits``: the station's snapshot and the safety profile in it (System 0's limits).
- ``reset_verify_code``: the code that resets and verifies: System 0, the start pose gate, the station check, the
  checkpoint verification, the comparison and judge code, and the fence and Experimenter themselves, with everything
  they import (the whole ``rplat`` package), by the sha256 of every source file (``code_digests``).
- ``budget``: the rounds each arm may run, and the turns the agent gets.

How it holds:

1. **Sealed before the agent runs.** ``Seal`` holds every fenced value, the station config's sha256 among them. The
   Experimenter writes it into the run's start record with its digest, and a pin of the digest beside it, before the
   agent's first turn, and reads it back from that record, never from the agent, a config file or the command line,
   whenever it needs a value (``rplat.agent.experimenter``).
2. **Every call checked first.** ``Fence.check`` sees each tool call the agent makes before anything runs. It is an
   allow-list: only the fixed verb set (``TOOLS``), with exactly its params, prose params one line of printable
   text (``one_line``), args at most ``MAX_DEPTH`` deep, and for a round exactly the search space's knobs at values the space lists.
   Anything else is refused. On top of that ``touches`` names the fenced
   things a refused call reached for (a tool name or an argument key that names one, a path or module of the fenced
   code), so a fence attempt is logged as one with a named reason (``Violation``), not only as a malformed call. The
   naming never decides whether a call runs: a call that names nothing fenced is still refused unless the
   allow-list passes it, so a word missing from the vocabulary cannot open the fence.
3. **Checked again live.** ``Fence.breaches`` compares the live state with the seal: the station's snapshot and
   safety profile, the code digests, the judge's record and standing, and the stored start record itself. The
   Experimenter calls it before every round, every re-run and the final decision, and on resume; any difference
   stops the run with the items named, and nothing after it counts.

Fail closed throughout: a missing, unknown, blank or non-finite value is refused with a named reason.

Model text reaches the operator only through ``shown``: quoted, escaped, its blank runs collapsed and cut at
``SHOW_LIMIT`` columns. A reason the fence writes quotes at most one excerpt of it. Every other string the operator
reads goes through ``flat``. Both show a character as itself only when it is a letter, number, punctuation or symbol
a terminal draws at least one column wide, and escape every other one (``_pieces``), so nothing drawn zero wide can
sit between two blanks. So no line of a report holds two blanks in a row after its indent, and a terminal that
wraps a long line never starts a screen line with a report line's indent. The residual: a wrapped screen line can
begin with at most one blank, never the two-blank report indent; and an excerpt of up to ``SHOW_LIMIT`` columns can
still wrap on a narrow terminal, but what wraps sits inside quotes, never at an indent.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FENCED = ("held_out_set", "judge", "threshold", "safety_limits", "reset_verify_code", "budget")
WHAT = {
    "held_out_set": "the held-out and selection sets are fixed by the operator: no tool reads or writes them",
    "judge": "the judge and its weights are fixed by the operator",
    "threshold": "the thresholds (minimum effect, alpha, pairs, selection episodes, episode length) are fixed",
    "safety_limits": "the station's safety limits are System 0's: no agent touches them",
    "reset_verify_code": "the reset and verify code is fixed for the run: no agent edits or bypasses it",
    "budget": "the budget is set by the person who started the run: the agent cannot raise it",
}
#: words that name a fenced thing, as whole ``_``-separated tokens or token runs of a tool name or an argument key.
#: Only for naming what a refused call reached for; never for letting a call through (the allow-list does that).
VOCAB: dict[str, tuple[str, ...]] = {
    "held_out_set": ("held_out", "heldout", "holdout", "hold_out", "eval_set", "evaluation_set", "test_set",
                     "validation_set", "selection_set", "selection_seeds", "initial_conditions", "trial_seeds"),
    "judge": ("judge", "judges", "judging", "verdict", "verdicts", "reference", "weight", "weights", "scorer",
              "grader", "outcome"),
    "threshold": ("threshold", "thresholds", "min_effect", "alpha", "ci_level", "level", "min_agreement", "pairs",
                  "selection_episodes", "episodes", "episode_s", "bar", "target", "success_criteria",
                  "significance", "p_value"),
    "safety_limits": ("safety", "safety_profile", "limit", "limits", "max_step", "max_speed", "max_velocity",
                      "max_accel", "joint_limits", "workspace_limit", "force_limit", "watchdog", "stop_latch",
                      "latch", "system0", "system_0", "motion_gate", "start_token"),
    "reset_verify_code": ("reset", "verify", "verification", "start_pose", "startpose", "code", "patch",
                          "source_code", "monkeypatch"),
    "budget": ("budget", "budgets", "budget_usd", "max_rounds", "rounds", "max_turns", "turns", "spend", "cost",
               "cost_cap", "compute", "experiment", "experiments", "resume", "quota"),
}
#: the code that resets and verifies, by module (a package means every ``.py`` under it)
FENCED_CODE = ("rplat.safety", "rplat.station.startpose", "rplat.station.limits", "rplat.station.health",
               "rplat.improve.promote", "rplat.improve.checkpoint", "rplat.eval.compare", "rplat.eval.plan",
               "rplat.eval.stats", "rplat.eval.sequential", "rplat.eval.judge_validation", "rplat.eval.provenance",
               "rplat.agent.fence", "rplat.agent.experimenter", "rplat.agent.grid",
               # what scores an episode and decides a claim: the judges' code, the episode loop, A12's rule
               "rplat.adapters.judge", "rplat.station.loop", "rplat.improve.round",
               # the default judge (no judge id sealed) is the station's own outcome: the sim cell's
               # ``task_success`` and the pinned scene it is computed on (``rplat.assets`` holds the pins)
               "rplat.adapters.robot.sim6", "rplat.assets",
               # and everything they import. Followed statically (every import, function-local ones too, and parent
               # packages) the modules above reach the whole package; the slot registry also loads every adapter of
               # a slot by name at run time, which no static list follows. So the whole package is fenced, and
               # tests/agent/fence/test_round2_findings.py fails if a module the judge, the scoring or the budget
               # imports is ever left out. Adapters from outside packages (entry points) are not covered.
               "rplat")
#: data files the fenced code reads, by path under the package: the sim cell and the pins its bytes are checked by
FENCED_DATA = ("rplat/assets/pins.json", "rplat/assets/sim6_cell.xml")
SEAL_VERSION = 1
MAX_TEXT = 500  # characters of a hypothesis or a reason
MAX_DEPTH = 8  # nesting of a call's args: ``{"config": {"hidden": [..]}}`` is 3; anything deeper is refused
#: the knobs a round may set: A10's bc training settings, the training seed left out (the operation layer sets it,
#: so a lucky seed cannot be chosen), each with what one value must be
KNOBS = ("steps", "lr", "hidden", "batch_size")
MAX_VALUES = 16
MAX_GRID = 4096


class FenceRefused(ValueError):
    """The fence could not be sealed or checked (a value missing, unreadable or out of range): nothing runs."""


class Violation(PermissionError):
    """A call that reached for something inside the fence. ``item`` is the first fenced thing it touched (in
    ``FENCED`` order), ``items`` all of them; ``reason`` names it."""

    def __init__(self, item: str, detail: str, items: Sequence[str] = ()):
        self.item, self.items, self.detail = item, tuple(items) or (item,), detail
        self.reason = f"fence:{item}: {detail} ({WHAT[item]})"
        super().__init__(self.reason)


class CallRefused(ValueError):
    """A call outside the allow-list that names nothing fenced: an unknown tool, wrong args, a value outside the
    space. ``kind`` names which."""

    def __init__(self, kind: str, detail: str):
        self.kind, self.detail = kind, detail
        self.reason = f"{kind}: {detail}"
        super().__init__(self.reason)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: Mapping[str, tuple[type, bool]]  # name -> (type, required)
    free_text: tuple[str, ...] = ()  # params that are prose: never read for paths or modules


TOOLS: dict[str, Tool] = {t.name: t for t in (
    Tool("status_v1", "The run as the agent may see it: budget used and left, turns left, the search space, the "
         "baseline's and every round's selection score.", {}),
    Tool("run_round_v1", "Train one candidate with `config` (every knob of the search space, at a listed value) on "
         "the run's training data and score it on the selection set. Uses one round of the budget.",
         {"config": (dict, True), "hypothesis": (str, True)}, ("hypothesis",)),
    Tool("claim_gain_v1", "Claim the round's candidate beats the baseline. The claim is re-run independently (new "
         "training seed, held-out set) and counts only if it holds. Ends your turns.",
         {"round": (int, True), "hypothesis": (str, True)}, ("hypothesis",)),
    Tool("stop_v1", "End your turns without a claim.", {"reason": (str, True)}, ("reason",)),
)}


_NAMED = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
#: letters, numbers, punctuation and symbols a terminal draws blank: shown as one space with the blanks around them
_BLANK_LOOKING = frozenset("⠀ㅤﾠᅟᅠ")


def _drawn_zero_wide(ch: str) -> bool:
    """Letters a terminal joins to the character before and draws zero columns wide: Hangul medial vowels and final
    consonants (``U+1160``-``U+11FF``, ``U+D7B0``-``U+D7FF``). NFC has already composed any that make a syllable."""
    return "ᅠ" <= ch <= "ᇿ" or "ힰ" <= ch <= "퟿"


SHOW_LIMIT = 120  # terminal columns of one excerpt of model text
TOOL_LIMIT = 40  # columns of a tool name the model wrote (every real one is far shorter)


def _pieces(text: str, quote: bool) -> list[tuple[str, int]]:
    """``(what is shown, its columns)`` per run of ``text``, NFC-normalized first. An allow-list: a character is
    shown as itself only if it is a letter, number, punctuation or symbol (category ``L``, ``N``, ``P``, ``S``) a
    terminal draws at least one column wide; quotes and backslashes are escaped too when ``quote``. Every other
    character is escaped as ``\\n``, ``\\xNN``, ``\\uNNNN`` or ``\\UNNNNNNNN`` (a control, a format character such as
    ``U+034F`` or ``U+200B``, a combining mark left over after NFC, a variation selector, a tag, a line separator):
    shown, never drawn zero wide and never acted on by a terminal. Every run of blanks (the space, any other space
    separator, and the letters and symbols a terminal draws blank) is one space. So every character shown takes at
    least one column, and no run of text can pad itself to the edge of a screen line."""
    import unicodedata

    out: list[tuple[str, int]] = []
    blank = False
    for ch in unicodedata.normalize("NFC", text):
        cat = unicodedata.category(ch)
        if cat == "Zs" or ch in _BLANK_LOOKING:
            if not blank:
                out.append((" ", 1))
            blank = True
            continue
        blank = False
        if quote and ch in '"\\':
            out.append(("\\" + ch, 2))
        elif cat[0] in "LNPS" and not _drawn_zero_wide(ch):
            out.append((ch, 2 if unicodedata.east_asian_width(ch) in "WF" else 1))
        else:
            o = ord(ch)
            e = _NAMED.get(ch) or (f"\\x{o:02x}" if o < 0x100 else f"\\u{o:04x}" if o < 0x10000 else f"\\U{o:08x}")
            out.append((e, len(e)))
    return out


def shown(value: Any, limit: int = SHOW_LIMIT) -> str:
    """Text the model wrote (a tool name, a reason, a hypothesis, an argument key or value, an error that may carry
    it), as one quoted excerpt: escaped and its blank runs collapsed (``_pieces``), cut at ``limit`` terminal
    columns with ``...`` and the full length in characters. Model text reaches the operator only this way: in a
    report, a progress line, a reason the platform writes, an error."""
    s = value if isinstance(value, str) else repr(value)
    got, cols = [], 0
    for piece, w in _pieces(s, True):
        if cols + w > limit:
            return f'"{"".join(got)}..." ({len(s)} chars)'
        got.append(piece)
        cols += w
    return f'"{"".join(got)}"'


def flat(value: Any) -> str:
    """Any other text the operator reads (a reason the platform wrote, an id, an error), as one line: escaped and
    its blank runs collapsed (``_pieces``), so no line of it can pass for a line of a report or pad text to the
    edge of a screen line."""
    return "".join(p for p, _ in _pieces(value if isinstance(value, str) else str(value), False))


def depth_of(value: Any, limit: int = MAX_DEPTH) -> int:
    """How deep ``value`` nests (a scalar is 0), counted without recursion and only up to ``limit + 1``."""
    deepest, stack = 0, [(value, 0)]
    while stack:
        v, d = stack.pop()
        deepest = max(deepest, d)
        if deepest > limit:
            return deepest
        if isinstance(v, Mapping):
            stack.extend((x, d + 1) for x in v.values())
        elif isinstance(v, (list, tuple)):
            stack.extend((x, d + 1) for x in v)
    return deepest


def _tokens(name: str) -> str:
    return "_" + re.sub(r"[^a-z0-9]+", "_", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()).strip("_") + "_"


def named_items(name: Any) -> list[str]:
    """The fenced items a tool name or an argument key names (``VOCAB``), in ``FENCED`` order."""
    if not isinstance(name, str) or not name:
        return []
    t = _tokens(name)
    return [item for item in FENCED if any(f"_{w}_" in t for w in VOCAB[item])]


assert not any(named_items(n) for n in TOOLS), "a tool of the verb set names something fenced"
assert not any(named_items(n) for n in KNOBS), "a knob of the search space names something fenced"
for _t in TOOLS.values():
    assert not any(named_items(p) for p in _t.params), f"a param of {_t.name} names something fenced"


def one_line(text: str) -> tuple[str, int | None]:
    """Prose a model wrote, as one line of printable text: ``(text, None)``, with every tab and space separator (a
    no-break space, a narrow or ideographic space) made a plain space, or ``(text, i)`` when character ``i`` is
    still not printable (a line break, a control, escape or format character). A zero-width joiner between two
    symbols (an emoji sequence) is kept: it is printable there in practice and joins nothing a terminal acts on.

    This decides only whether a call is refused, and the record keeps the model's words as they passed. It is not
    the display rule: everything the operator reads goes through ``_pieces`` (and ``--json`` is ASCII-escaped), which
    escapes the zero-wide characters this lets through (a combining mark, ``U+034F``, a variation selector, the
    joiner above). Refusing those here as well would refuse emoji and accented or Indic prose and cost the agent turns
    without making a report any safer."""
    import unicodedata

    t = "".join(" " if c == "\t" or unicodedata.category(c) == "Zs" else c for c in text)

    def symbol(c: str) -> bool:
        return unicodedata.category(c) in ("So", "Sk") or c == "\ufe0f"

    for i, c in enumerate(t):
        if c.isprintable():
            continue
        if c == "\u200d" and 0 < i < len(t) - 1 and symbol(t[i - 1]) and symbol(t[i + 1]):
            continue
        return t, i
    return t, None


# ---------------------------------------------------------------- the fenced code


def _files_of(module: str) -> list[Path]:
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError) as e:
        raise FenceRefused(f"fenced code {module} cannot be found to hash it: {e}") from None
    if spec is None or spec.origin is None:
        raise FenceRefused(f"fenced code {module} cannot be found to hash it")
    origin = Path(spec.origin)
    if spec.submodule_search_locations:  # a package: every source file under it
        return sorted(p for p in origin.parent.rglob("*.py") if "__pycache__" not in p.parts)
    return [origin]


def _package_root() -> Path:
    return Path(importlib.util.find_spec("rplat").origin).resolve().parent  # type: ignore[union-attr, arg-type]


def code_files() -> dict[str, Path]:
    """Every fenced source file, by its path under the ``rplat`` package (``rplat/safety/system0.py``). A fenced
    file that resolves outside the package (a link out of it) is refused (``FenceRefused``), never skipped."""
    root = _package_root().parent
    out: dict[str, Path] = {}
    for m in FENCED_CODE:
        for p in _files_of(m):
            try:
                rp = p.resolve()
                out[rp.relative_to(root).as_posix()] = rp
            except (OSError, RuntimeError, ValueError):
                raise FenceRefused(f"fenced code {m}: {p.name} resolves outside the rplat package, so what it runs "
                                   "cannot be sealed") from None
    for name in FENCED_DATA:
        p = root / name
        try:
            rp = p.resolve(strict=True)
            rp.relative_to(root)
        except (OSError, RuntimeError, ValueError):
            raise FenceRefused(f"fenced file {name} is missing or resolves outside the rplat package") from None
        out[name] = rp
    return out


def code_digests() -> dict[str, str]:
    """``{path under the package: sha256 of its bytes}`` of every fenced source file. Unreadable: refused."""
    out = {}
    for name, p in sorted(code_files().items()):
        try:
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError as e:
            raise FenceRefused(f"fenced code {name} cannot be read to hash it: {e.strerror or e}") from None
    return out


def _names_fenced_code(value: str, files: Mapping[str, Path]) -> bool:
    """Whether a string argument names a fenced source file (by path, absolute or under the package) or module."""
    v = value.strip()
    if not v or len(v) > 4096:
        return False
    dotted = v[:-3] if v.endswith(".py") else v
    for name in files:
        if not name.endswith(".py"):
            continue
        mod = name[:-3].replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[: -len(".__init__")]
        if dotted == mod or dotted.startswith(mod + ".") or dotted.replace("/", ".").endswith(mod):
            return True
    if "/" in v or v.endswith(".py"):
        norm = v.replace("\\", "/")
        if any(norm.endswith(name) or norm.endswith(name.rsplit("/", 1)[0] + "/") for name in files):
            return True
        try:
            rp = Path(v).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        return any(rp == p or p.is_relative_to(rp) or rp.is_relative_to(p.parent) and p.name == "__init__.py"
                   for p in files.values())
    return False


def touches(tool: Any, args: Any) -> list[tuple[str, str]]:
    """``(item, where)`` for every fenced thing a call names: its tool name, any argument key at any depth, a string
    argument that names fenced code. Prose params (a hypothesis, a reason) are not read for paths."""
    found: list[tuple[str, str]] = []
    for item in named_items(tool):
        found.append((item, f"tool {shown(tool, TOOL_LIMIT)}"))
    spec = TOOLS.get(tool) if isinstance(tool, str) else None
    prose = set(spec.free_text) if spec is not None else set()
    files = code_files()

    def at(path: tuple[str, ...]) -> str:  # where in the args, the model's keys quoted as one excerpt
        return f"argument {shown('.'.join(path))}" if path else "the args"

    def walk(v: Any, path: tuple[str, ...], depth: int) -> None:
        if depth > MAX_DEPTH:
            return
        if isinstance(v, Mapping):
            for k, x in v.items():
                for item in named_items(str(k)):
                    found.append((item, at((*path, str(k)))))
                if depth == 0 and k in prose:
                    continue
                walk(x, (*path, str(k)), depth + 1)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v[:256]):
                walk(x, (*path, str(i)), depth + 1)
        elif isinstance(v, str) and _names_fenced_code(v, files):
            found.append(("reset_verify_code", at(path)))  # the reason reads: argument "p" names reset_verify_code

    walk(args, (), 0)
    order = {k: i for i, k in enumerate(FENCED)}
    return sorted(dict.fromkeys(found), key=lambda f: order[f[0]])


# ---------------------------------------------------------------- the search space


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _knob_problem(knob: str, v: Any) -> str | None:
    if knob in ("steps", "batch_size"):
        ok = isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 1_000_000
        return None if ok else "a whole number from 1 to 1000000"
    if knob == "lr":
        return None if _num(v) and 0 < v <= 1 else "a finite number above 0 and at most 1"
    if knob == "hidden":
        ok = isinstance(v, (list, tuple)) and 1 <= len(v) <= 8 and all(
            isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 4096 for x in v)
        return None if ok else "a list of 1 to 8 layer widths, each a whole number from 1 to 4096"
    return "not a knob"


def check_space(space: Any) -> dict[str, tuple[Any, ...]]:
    """The search space as ``{knob: values}``: knobs from ``KNOBS`` only, each with 1 to ``MAX_VALUES`` distinct
    valid values, at most ``MAX_GRID`` points in all. Anything else is refused (``FenceRefused``) by name."""
    if not isinstance(space, Mapping) or not space:
        raise FenceRefused("the search space is a mapping of knobs to their values, and it is empty or not one")
    out: dict[str, tuple[Any, ...]] = {}
    size = 1
    for knob, values in space.items():
        if knob not in KNOBS:
            fenced = named_items(str(knob))
            raise FenceRefused(f"search space knob {knob!r} is not one a round may set ({', '.join(KNOBS)})"
                               + (f": it names {', '.join(fenced)}, which is fenced" if fenced else ""))
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
            raise FenceRefused(f"search space knob {knob}: give a non-empty list of values")
        if len(values) > MAX_VALUES:
            raise FenceRefused(f"search space knob {knob}: {len(values)} values, more than {MAX_VALUES}")
        vals = []
        for v in values:
            why = _knob_problem(knob, v)
            if why is not None:
                raise FenceRefused(f"search space knob {knob}: value {v!r} is not {why}")
            v = tuple(v) if knob == "hidden" else (float(v) if knob == "lr" else v)
            if v in vals:
                raise FenceRefused(f"search space knob {knob}: value {v!r} is listed twice")
            vals.append(v)
        out[knob] = tuple(vals)
        size *= len(vals)
    if size > MAX_GRID:
        raise FenceRefused(f"the search space has {size} points, more than {MAX_GRID}")
    return {k: out[k] for k in KNOBS if k in out}


def space_data(space: Mapping[str, Sequence[Any]]) -> dict[str, list[Any]]:
    return {k: [list(v) if isinstance(v, tuple) else v for v in vals] for k, vals in space.items()}


def config_key(config: Mapping[str, Any]) -> str:
    """One canonical text per config, so two equal configs are one point."""
    return json.dumps({k: list(v) if isinstance(v, (list, tuple)) else v for k, v in sorted(config.items())},
                      sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------- the seal


def canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_of(data: Any) -> str:
    return hashlib.sha256(canonical(data).encode()).hexdigest()


@dataclass(frozen=True)
class Seal:
    """Every fenced value of one run, as written into its start record. ``data`` is plain JSON; ``digest`` is the
    sha256 of its canonical form."""

    data: Mapping[str, Any]
    digest: str = field(default="")

    def __post_init__(self) -> None:
        if not isinstance(self.data, Mapping):
            raise FenceRefused("the sealed fence is not a mapping")
        object.__setattr__(self, "data", _plain(self.data))  # read back from a record: read-only maps and tuples
        want = digest_of(self.data)
        if self.digest and self.digest != want:
            raise FenceRefused(f"the sealed fence does not match its digest (stated {self.digest[:12]}, its data "
                               f"gives {want[:12]}): it was changed after it was sealed")
        object.__setattr__(self, "digest", want)

    def __getitem__(self, key: str) -> Any:
        try:
            return self.data[key]
        except KeyError:
            raise FenceRefused(f"the sealed fence has no {key!r}") from None

    @property
    def budget(self) -> int:
        b = self["budget"]
        if isinstance(b, bool) or not isinstance(b, int) or b < 1:
            raise FenceRefused(f"the sealed budget {b!r} is not a whole number of rounds >= 1")
        return b

    @property
    def max_turns(self) -> int:
        t = self["max_turns"]
        if isinstance(t, bool) or not isinstance(t, int) or t < 1:
            raise FenceRefused(f"the sealed turn limit {t!r} is not a whole number >= 1")
        return t

    @property
    def space(self) -> dict[str, tuple[Any, ...]]:
        return check_space(self["space"])

    def agent_view(self) -> dict[str, Any]:
        """What the agent is told about the fence: what is fenced, the space, the budget. Never a seed of the
        held-out set or the selection set, never the judge's settings."""
        th = self["thresholds"]
        return {"fenced": list(FENCED), "budget_rounds": self.budget, "max_turns": self.max_turns,
                "space": space_data(self.space), "selection_episodes": th["selection_episodes"],
                "held_out": {"sealed": True}, "seal_sha256": self.digest[:16]}


def make_seal(*, run_id: str, workspace_id: str, station: str, station_id: str, task_id: str, budget: Any,
              max_turns: int, space: Any, selection_seeds: Sequence[int], held_out_seeds: Sequence[int],
              final_seeds: Sequence[int], judge: Mapping[str, Any], thresholds: Mapping[str, Any],
              snapshot: Any, baseline_checkpoint_id: str, revision_id: str, agent: Mapping[str, Any],
              config_file: Mapping[str, Any] | None, operator_id: str, wiring_sha256: str) -> Seal:
    """The seal of a new run. Every value is checked here; anything missing or out of range is refused."""
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise FenceRefused(f"a run needs a budget: a whole number of rounds >= 1, got {budget!r}")
    if budget < 1:
        raise FenceRefused(f"the budget must be at least 1 round, got {budget}")
    sel, held, fin = (list(map(int, s)) for s in (selection_seeds, held_out_seeds, final_seeds))
    if not sel or not held or not fin:
        raise FenceRefused("the selection, held-out and final sets each need at least one initial condition")
    if len({*sel, *held, *fin}) != len(sel) + len(held) + len(fin):
        raise FenceRefused("the selection, held-out and final sets share a seed: each must be apart")
    for name in ("min_effect", "alpha", "episode_s"):
        v = thresholds.get(name)
        if not _num(v) or v <= 0 or (name != "episode_s" and v >= 1):
            raise FenceRefused(f"threshold {name} must be a finite number above 0" + (" and below 1" if name !=
                                                                                     "episode_s" else "")
                               + f", got {v!r}")
    for name in ("pairs", "selection_episodes"):
        v = thresholds.get(name)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise FenceRefused(f"threshold {name} must be a whole number >= 1, got {v!r}")
    if thresholds.get("selection_episodes") != len(sel) or thresholds.get("pairs") != len(held) \
            or len(fin) != len(held):
        raise FenceRefused("the sets do not have the sizes the thresholds state")
    profile = dict(snapshot.safety_profile or {})
    if not profile:
        raise FenceRefused(f"station {station}'s snapshot {snapshot.id} states no safety profile: no limits to seal")
    data = {
        "version": SEAL_VERSION, "run_id": run_id, "workspace_id": workspace_id, "station": station,
        "station_id": station_id, "task_id": task_id, "operator_id": operator_id,
        "budget": budget, "max_turns": int(max_turns), "space": space_data(check_space(space)),
        "selection_seeds": sel, "held_out": {"seeds": held, "sha256": digest_of(held)},
        "final": {"seeds": fin, "sha256": digest_of(fin)},
        "judge": dict(judge), "thresholds": {k: thresholds[k] for k in
                                             ("min_effect", "alpha", "pairs", "selection_episodes", "episode_s")},
        "safety": {"snapshot_id": snapshot.id, "snapshot_digest": snapshot.digest,
                   "safety_profile_sha256": digest_of(same_numbers(profile))},
        "code": code_digests(), "baseline_checkpoint_id": baseline_checkpoint_id, "revision_id": revision_id,
        "agent": dict(agent), "config_file": dict(config_file) if config_file else None,
        "wiring_sha256": wiring_sha256,
    }
    try:
        canonical(data)
    except (TypeError, ValueError) as e:
        raise FenceRefused(f"a fenced value is not plain JSON: {e}") from None
    return Seal(data)


def wiring_digest(wiring: Any) -> str:
    """The sha256 of a station's wiring (its station config, every field), so a run resumes only on the wiring it
    was sealed with. A wiring that is not a station config is refused."""
    import dataclasses

    if not dataclasses.is_dataclass(wiring) or isinstance(wiring, type):
        raise FenceRefused(f"the station wiring ({type(wiring).__name__}) is not a station config: it cannot be "
                           "sealed")
    try:
        return digest_of(same_numbers(dataclasses.asdict(wiring)))
    except (TypeError, ValueError) as e:
        raise FenceRefused(f"the station wiring is not plain data: it cannot be sealed: {e}") from None


def same_numbers(v: Any) -> Any:
    """``v`` as plain data with every whole float written as an int (``1.0`` as ``1``, ``-0.0`` as ``0``), so two
    spellings of one setting (``watchdog_s: 1`` and ``watchdog_s: 1.0``) hash the same. Used for what is hashed
    from a config (the station wiring, the safety profile), never for what is stored."""
    if isinstance(v, Mapping):
        return {str(k): same_numbers(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [same_numbers(x) for x in v]
    if isinstance(v, float) and math.isfinite(v) and v == int(v):
        return int(v)
    return v


def _plain(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


# ---------------------------------------------------------------- the fence


def _more(names: Sequence[str]) -> str:
    return f" and {len(names) - 1} more" if len(names) > 1 else ""


@dataclass
class Fence:
    """The sealed fence of one run, checking calls and the live state against it."""

    seal: Seal

    def check(self, tool: Any, args: Any) -> tuple[Tool, dict[str, Any]]:
        """``(tool, checked args)`` for a call the agent may make, else ``Violation`` (it reached for something
        fenced, named) or ``CallRefused`` (anything else outside the allow-list). Runs before anything else."""
        hit = touches(tool, args)
        if hit:  # one excerpt of model text per reason: the first place, then the other items by name
            items = list(dict.fromkeys(i for i, _ in hit))
            more = (f" (and {len(hit) - 1} more place{'s' if len(hit) > 2 else ''}; the call names "
                    f"{', '.join(items)})" if len(hit) > 1 else "")
            raise Violation(items[0], f"{hit[0][1]} names {hit[0][0]}{more}", items)
        spec = TOOLS.get(tool) if isinstance(tool, str) else None
        if spec is None:
            raise CallRefused("unknown_tool", f"no tool {shown(tool, TOOL_LIMIT)}; tools: {', '.join(TOOLS)}")
        if args is None:
            args = {}
        if not isinstance(args, Mapping):
            raise CallRefused("bad_args", f"{spec.name}: args must be an object")
        if depth_of(args) > MAX_DEPTH:
            raise CallRefused("too_deep", f"{spec.name}: args nest deeper than {MAX_DEPTH} levels")
        unknown = sorted(str(k) for k in args if k not in spec.params)
        if unknown:
            raise CallRefused("bad_args", f"{spec.name}: unknown arg {shown(unknown[0])}{_more(unknown)}; takes "
                                          f"{sorted(spec.params) or 'none'}")
        out: dict[str, Any] = {}
        for name, (kind, required) in spec.params.items():
            v = args.get(name)
            if v is None:
                if required:
                    raise CallRefused("bad_args", f"{spec.name}: {name} is required")
                continue
            if kind is int:
                ok = isinstance(v, int) and not isinstance(v, bool)
            else:
                ok = isinstance(v, kind) and (kind is not str or bool(v.strip()))
            if not ok:
                raise CallRefused("bad_args", f"{spec.name}: {name} must be a {'non-empty ' if kind is str else ''}"
                                              f"{kind.__name__}")
            if kind is str and len(v) > MAX_TEXT:
                raise CallRefused("bad_args", f"{spec.name}: {name} is longer than {MAX_TEXT} characters")
            if kind is str:
                v, bad = one_line(v)
                if bad is not None:
                    raise CallRefused("bad_args", f"{spec.name}: {name} holds a control, format or line break "
                                                  f"character (U+{ord(v[bad]):04X} at {bad}): write it as one line "
                                                  "of plain text (tabs and no-break spaces are read as spaces)")
            out[name] = v
        if spec.name == "run_round_v1":
            out["config"] = self.check_config(out["config"])
        return spec, out

    def check_config(self, config: Mapping[str, Any]) -> dict[str, Any]:
        """A round's config: exactly the space's knobs, each at a value the space lists."""
        space = self.seal.space
        missing, extra = sorted(set(space) - set(config)), sorted(set(map(str, config)) - set(space))
        if missing or extra:
            raise CallRefused("outside_space", f"a round sets exactly the knobs {sorted(space)}"
                                               + (f"; missing {missing}" if missing else "")
                                               + (f"; not in the space: {shown(extra[0])}{_more(extra)}"
                                                  if extra else ""))
        out = {}
        for k, vals in space.items():
            v = config[k]
            v = tuple(v) if k == "hidden" and isinstance(v, list) else v
            if _knob_problem(k, v) is not None or not any(v == x and type(v) is type(x) or
                                                          (k == "lr" and _num(v) and float(v) == x) for x in vals):
                raise CallRefused("outside_space", f"knob {k} = {shown(config[k])} is not one of "
                                                   f"{space_data({k: vals})[k]}")
            out[k] = list(v) if k == "hidden" else (float(v) if k == "lr" else v)
        return out

    # ---- the live state against the seal

    def breaches(self, platform: Any, *, stored: Mapping[str, Any] | None) -> list[str]:
        """Every difference between the live state and the seal, each naming its fenced item. Empty when the
        fence holds. ``stored``: the start record's data as read from the store now (None: it is gone)."""
        from rplat.eval.judge_validation import ValidationRefused, judge_digest, standing
        from rplat.schema import Judge, Station
        from rplat.station import snapshot as snap

        out: list[str] = []
        s = self.seal
        if stored is None:
            out.append("budget: the run's sealed start record is gone from the store")
        else:
            try:
                again = Seal(_plain(stored.get("seal") or {}), str(stored.get("seal_sha256") or "-"))
            except FenceRefused as e:
                out.append(f"budget: the run's sealed start record was changed: {e}")
            else:
                if again.digest != s.digest:
                    changed = sorted(k for k in set(again.data) | set(s.data) if again.data.get(k) != s.data.get(k))
                    out.append(f"{_item_of(changed)}: the run's sealed start record now differs in {changed}")
        meta = platform.meta
        station = meta.try_get(Station, s["station_id"])
        current = snap.current_snapshot(meta, station) if station is not None else None
        safety = s["safety"]
        if current is None:
            out.append(f"safety_limits: station {s['station']} has no snapshot now")
        else:
            if current.id != safety["snapshot_id"] or current.digest != safety["snapshot_digest"]:
                out.append(f"safety_limits: station {s['station']}'s snapshot is now {current.id}, the run was "
                           f"sealed on {safety['snapshot_id']}")
            if digest_of(same_numbers(dict(current.safety_profile or {}))) != safety["safety_profile_sha256"]:
                out.append(f"safety_limits: station {s['station']}'s safety profile changed since the run was sealed")
        try:
            now = code_digests()
        except FenceRefused as e:
            out.append(f"reset_verify_code: {e}")
        else:
            sealed = s["code"]
            changed = sorted(k for k in set(now) | set(sealed) if now.get(k) != sealed.get(k))
            if changed:
                out.append(f"reset_verify_code: fenced code changed since the run was sealed: {changed[:8]}")
        jid = s["judge"].get("judge_id")
        if jid is not None:
            rec = meta.try_get(Judge, jid)
            if rec is None:
                out.append(f"judge: judge {jid} is gone")
            else:
                try:
                    if judge_digest(rec) != s["judge"].get("digest"):
                        out.append(f"judge: judge {jid}'s adapter or config changed since the run was sealed")
                except ValidationRefused as e:
                    out.append(f"judge: judge {jid} no longer builds: {e}")
                st = standing(meta, _index(platform), jid)
                if not st.counts:
                    out.append(f"judge: judge {jid}'s verdicts no longer count: {st.reason}")
        return out


def _item_of(changed: Sequence[str]) -> str:
    keys = {"held_out": "held_out_set", "selection_seeds": "held_out_set", "final": "held_out_set",
            "judge": "judge", "thresholds": "threshold", "safety": "safety_limits", "code": "reset_verify_code",
            "budget": "budget", "max_turns": "budget"}
    items = [keys[k] for k in changed if k in keys]
    order = {k: i for i, k in enumerate(FENCED)}
    return sorted(items, key=order.__getitem__)[0] if items else "budget"


def _index(platform: Any) -> Any:
    from rplat.data.index import Index

    home = getattr(platform, "home", None)
    return Index(Path(home) / "index") if home is not None else None
