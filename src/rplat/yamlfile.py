"""The one YAML reader for every settings or config file rplat reads: PyYAML's safe loader, plus a refusal of any
key that appears twice in one mapping.

PyYAML keeps the last of two equal keys, so a later line silently replaces an earlier one (``ask_above: "1.00"``
then ``ask_above: "500.00"`` reads 500.00; a second ``spend:`` section drops the first). Here that is refused by
name: the key's path, and the line of each occurrence. Keys are compared as YAML reads them, so ``total_cap`` and
``"total_cap"``, or ``yes`` and ``true``, are the same key.

Everything else loads exactly as ``yaml.safe_load`` does. Anchors and aliases are unchanged. A merge key (``<<``)
is unchanged too: the keys it brings in are defaults that the mapping's own keys override, as the YAML merge rule
says, and that is not a duplicate; two ``<<`` keys in one mapping are.
"""
from __future__ import annotations

from typing import Any

import yaml

MERGE_TAG = "tag:yaml.org,2002:merge"


class DuplicateKey(yaml.YAMLError):
    """A mapping states one key twice. ``path`` names the key (``spend.ask_above``), ``lines`` both lines (1-based)."""

    def __init__(self, path: str, first: int, second: int):
        self.path, self.lines = path, (first, second)
        super().__init__(f"duplicate key {path!r} at line {first} and line {second}: the later one would silently "
                         "replace the earlier, so neither is used; keep one")


class NotYaml(yaml.YAMLError):
    """Text that is not valid YAML, said without quoting the text: what is wrong and where (line, column), never a
    source excerpt or a value from the file, so a secret in a broken settings file is not echoed into a message."""


def _where(mark: yaml.Mark | None, line_offset: int) -> str:
    return "" if mark is None else f" at line {mark.line + 1 + line_offset}, column {mark.column + 1}"


def plain_error(e: yaml.MarkedYAMLError, line_offset: int) -> str:
    """PyYAML's message without its source snippets: ``while parsing a flow sequence at line 1, column 7: expected
    ',' or ']', but got '<stream end>' at line 2, column 1``."""
    parts = [f"{text}{_where(mark, line_offset)}" for text, mark in ((e.context, e.context_mark),
                                                                       (e.problem, e.problem_mark)) if text]
    return ": ".join(parts) or f"{type(e).__name__}{_where(e.problem_mark, line_offset)}"


def key_text(key: Any) -> str:
    """A key as the file wrote it: ``true`` and ``null``, not Python's ``True`` and ``None``."""
    if isinstance(key, str):
        return key
    if isinstance(key, bool):
        return "true" if key else "false"
    if key is None:
        return "null"
    return repr(key)


def _built_key(loader: yaml.SafeLoader, key_node: yaml.ScalarNode) -> Any:
    """The key PyYAML itself builds from ``key_node`` in a mapping. Building a mapping, PyYAML first rewrites some
    key tags (``flatten_mapping``: a bare ``=`` is YAML's value tag, built as the string '='). That same code runs
    here, on a copy in a mapping of its own, so the document's nodes stay as composed until PyYAML builds them."""
    copy = yaml.ScalarNode(key_node.tag, key_node.value, key_node.start_mark, key_node.end_mark, key_node.style)
    loader.flatten_mapping(yaml.MappingNode("tag:yaml.org,2002:map", [(copy, yaml.ScalarNode("tag:yaml.org,2002:null", ""))]))
    return loader.construct_object(copy, deep=True)


def _check(loader: yaml.SafeLoader, node: yaml.Node, path: tuple[str, ...], line_offset: int,
           seen: set[int]) -> None:
    """Walk the composed node tree before anything is built: every mapping's keys, compared as YAML reads them."""
    if id(node) in seen:  # an alias points back at a node already walked (or at an ancestor)
        return
    seen.add(id(node))
    if isinstance(node, yaml.MappingNode):
        first: dict[Any, int] = {}
        for key_node, value_node in node.value:
            if key_node.tag == MERGE_TAG:
                key: Any = ("<<",)  # a merge key: one per mapping, like any other key
                name = "<<"
            elif isinstance(key_node, yaml.ScalarNode):
                key = _built_key(loader, key_node)
                name = key_text(key)
                if key != key:  # NaN is never equal to itself: one stand-in so a repeated NaN is a duplicate
                    key = ("nan",)
            else:  # a sequence or mapping as a key: the safe loader refuses it when it builds the mapping
                _check(loader, value_node, (*path, "?"), line_offset, seen)
                continue
            line = key_node.start_mark.line + 1 + line_offset
            try:
                earlier = first.get(key)
            except TypeError:  # unhashable: the safe loader refuses it when it builds the mapping
                earlier = None
            else:
                if earlier is not None:
                    raise DuplicateKey(".".join((*path, name)), earlier, line)
                first[key] = line
            _check(loader, value_node, (*path, name), line_offset, seen)
    elif isinstance(node, yaml.SequenceNode):
        for i, item in enumerate(node.value):
            _check(loader, item, (*path, f"[{i}]"), line_offset, seen)


def load(text: str, *, line_offset: int = 0) -> Any:
    """``text`` read as ``yaml.safe_load`` reads it, refusing a key stated twice in one mapping (``DuplicateKey``,
    a ``yaml.YAMLError``). ``line_offset`` is added to reported lines when ``text`` starts part way into a file.
    The caller names the file in its own message. Any other refusal is a ``NotYaml`` (also a ``yaml.YAMLError``)
    whose message names the problem, line and column but never quotes the text."""
    loader = yaml.SafeLoader(text)
    try:
        node = loader.get_single_node()
        if node is None:
            return None
        _check(loader, node, (), line_offset, set())
        return loader.construct_document(node)
    except yaml.MarkedYAMLError as e:
        raise NotYaml(plain_error(e, line_offset)) from None
    except (ValueError, KeyError, AttributeError, OverflowError) as e:
        # a tagged scalar PyYAML's own constructor fails on (``!!int x``, ``!!bool x``, ``!!timestamp x``): its
        # message quotes the value, so only the kind of failure is said
        raise NotYaml(f"a tagged value cannot be built as its tag says ({type(e).__name__})") from None
    finally:
        loader.dispose()
