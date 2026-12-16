"""Platform configuration: which adapter fills each slot, and where data lives.

Defaults are fully local and offline: meta ``sqlite``, blob ``local``, no other slot chosen. Override with
``rplat.yaml`` in the working directory or ``RPLAT_<SLOT>`` env vars (e.g. ``RPLAT_META=postgres``).

Fails closed: an ``rplat.yaml`` that does not parse, an unknown key, a malformed entry, or an adapter name that
is not registered is refused, never silently replaced. A fake adapter (tests only) is refused unless ``allow_fakes`` is set
(``allow_fakes: true`` in ``rplat.yaml`` or ``RPLAT_ALLOW_FAKES=1``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rplat import yamlfile

CHOOSABLE = ("meta", "blob", "metrics", "trainer", "planner")  # slots the platform builds from config today
REQUIRED = ("meta", "blob")
QUOTA_KEYS = frozenset({"cap_bytes", "warn_fraction"})  # the storage cap (rplat.store.quota); it has no off switch
YAML_KEYS = frozenset({"home", "allow_fakes", "sync", "quota", *CHOOSABLE})


class ConfigError(ValueError):
    """A configuration that names something that does not exist or is not allowed."""


def _cap(v: Any, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 0 < v <= 2**63 - 1:
        got = "a decimal number" if isinstance(v, float) else _kind(v)
        raise ConfigError(f"{what} must be a whole number of bytes from 1 to {2**63 - 1}, got {got}")
    return v


def _kind(v: Any) -> str:
    """What a refused value is, never the value itself: a settings file can hold a secret (a password under a
    slot's config), and a refusal line must not echo it. ``a str``, ``a number out of range``, ``a mapping``."""
    if isinstance(v, bool):
        return "true or false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return "a number out of range"
    return {dict: "a mapping", list: "a list", str: "a string"}.get(type(v), f"a {type(v).__name__}")


def _slot_problem(v: Any) -> str:
    """Why a slot entry is not ``{adapter: <name>, config: {...}}``, by key name and kind only."""
    if not isinstance(v, dict):
        return f"got {_kind(v)}"
    extra = {yamlfile.key_text(k) for k in v} - {"adapter", "config"}
    if extra:
        return f"unknown keys {sorted(extra)}"
    if not isinstance(v.get("adapter"), str):
        return "adapter is missing" if "adapter" not in v else f"adapter is {_kind(v['adapter'])}, not a name"
    return f"config is {_kind(v['config'])}, not a mapping"


@dataclass
class SlotChoice:
    adapter: str
    config: dict[str, Any] = field(default_factory=dict)


def _truthy(v: str | None) -> bool:
    return (v or "").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    home: Path = field(default_factory=lambda: Path(os.environ.get("RPLAT_HOME", Path.home() / ".rplat")))
    meta: SlotChoice | None = field(default_factory=lambda: SlotChoice("sqlite"))
    blob: SlotChoice | None = field(default_factory=lambda: SlotChoice("local"))
    metrics: SlotChoice | None = None
    trainer: SlotChoice | None = None
    planner: SlotChoice | None = None
    sync: SlotChoice | None = None   # optional remote blob/meta to mirror into (offline-first)
    allow_fakes: bool = field(default_factory=lambda: _truthy(os.environ.get("RPLAT_ALLOW_FAKES")))
    cap_bytes: int | None = None  # None: 8 GB for remote blob adapters (under R2's free 10 GB), no cap for local
    warn_fraction: float = 0.8

    def resolve(self, choice: SlotChoice, slot: str) -> SlotChoice:
        cfg = dict(choice.config)
        if slot in ("meta", "metrics") and choice.adapter == "sqlite":
            cfg.setdefault("path", str(self.home / f"{slot}.db"))
        if slot == "blob" and choice.adapter == "local":
            cfg.setdefault("root", str(self.home / "blobs"))
        return SlotChoice(choice.adapter, cfg)

    def choices(self) -> dict[str, str | None]:
        """The adapter name configured for each choosable slot, None when none is."""
        return {s: (c.adapter if (c := getattr(self, s)) else None) for s in CHOOSABLE}

    def check(self, slot: str) -> type | None:
        """The adapter class configured for ``slot``, after refusing an unknown name or an unallowed fake."""
        from rplat import slots
        from rplat.slots.base import is_fake

        if slot not in CHOOSABLE:
            raise KeyError(f"{slot!r} is not chosen by config; choosable: {CHOOSABLE}")
        choice = getattr(self, slot)
        if choice is None:
            if slot in REQUIRED:
                raise ConfigError(f"{slot}: no adapter configured; the platform needs one")
            return None
        found = slots.adapters(slot)
        if choice.adapter not in found:
            raise ConfigError(f"{slot}: no adapter by the configured name; known: {sorted(found)}")
        cls = found[choice.adapter]
        if is_fake(cls) and not self.allow_fakes:
            raise ConfigError(f"{slot}: {choice.adapter!r} is a fake (tests only); set allow_fakes to use it")
        return cls

    def check_sync(self) -> type | None:
        """The adapter class ``sync`` mirrors into: a registered blob or meta adapter, a fake only if allowed."""
        from rplat import slots
        from rplat.slots.base import is_fake

        if self.sync is None:
            return None
        found = {**slots.adapters("blob"), **slots.adapters("meta")}
        if self.sync.adapter not in found:
            raise ConfigError(f"sync: no blob or meta adapter by the configured name; known: {sorted(found)}")
        cls = found[self.sync.adapter]
        if is_fake(cls) and not self.allow_fakes:
            raise ConfigError(f"sync: {self.sync.adapter!r} is a fake (tests only); set allow_fakes to use it")
        return cls

    def check_all(self) -> None:
        """Raise the first refusal for any slot or sync."""
        for s in CHOOSABLE:
            self.check(s)
        self.check_sync()

    def problems(self) -> dict[str, str]:
        """Slot (or ``sync``) -> why its choice is refused."""
        out = {}
        for s, run in [*((s, lambda s=s: self.check(s)) for s in CHOOSABLE), ("sync", self.check_sync)]:
            try:
                run()
            except ConfigError as e:
                out[s] = str(e)
        return out

    @classmethod
    def load(cls, path: str | Path | None = None, create_home: bool = True) -> "Config":
        c = cls()
        p = Path(path) if path else Path("rplat.yaml")
        home_from: Path | None = None
        try:
            text = p.read_text(encoding="utf-8") if p.exists() else None
        except (OSError, UnicodeError) as e:
            why = (f"not UTF-8 at byte {e.start}" if isinstance(e, UnicodeDecodeError)
                   else e.strerror or type(e).__name__ if isinstance(e, OSError) else type(e).__name__)
            raise ConfigError(f"{p}: cannot read it as UTF-8 text: {why}") from None
        if text is not None:
            try:
                d = yamlfile.load(text)
            except yaml.YAMLError as e:
                raise ConfigError(f"{p}: not valid YAML: {' '.join(str(e).split())}") from None
            d = {} if d is None else d
            if not isinstance(d, dict):
                raise ConfigError(f"{p}: must be a mapping of settings, got {type(d).__name__}")
            unknown = {yamlfile.key_text(k) for k in d} - YAML_KEYS
            if unknown:
                raise ConfigError(f"{p}: unknown keys {sorted(unknown)}; known: {sorted(YAML_KEYS)}")
            if "home" in d:
                if not isinstance(d["home"], str) or not d["home"]:
                    raise ConfigError(f"{p}: home must be a path, got {_kind(d['home'])}")
                try:
                    c.home = Path(d["home"]).expanduser()
                    home_from = p
                except RuntimeError:  # ~user with no such user
                    raise ConfigError(f"{p}: home cannot be expanded: no such user") from None
            if "allow_fakes" in d:
                if not isinstance(d["allow_fakes"], bool):
                    raise ConfigError(f"{p}: allow_fakes must be true or false, got {_kind(d['allow_fakes'])}")
                c.allow_fakes = d["allow_fakes"]
            if "quota" in d:
                q = d["quota"]
                if not isinstance(q, dict):
                    raise ConfigError(f"{p}: quota must be a mapping with keys {sorted(QUOTA_KEYS)}, got {_kind(q)}")
                if extra := {yamlfile.key_text(k) for k in q} - QUOTA_KEYS:
                    raise ConfigError(f"{p}: quota has unknown keys {sorted(extra)}; known: {sorted(QUOTA_KEYS)}")
                if "cap_bytes" in q:
                    c.cap_bytes = _cap(q["cap_bytes"], f"{p}: quota.cap_bytes")
                if "warn_fraction" in q:
                    wf = q["warn_fraction"]
                    if isinstance(wf, bool) or not isinstance(wf, (int, float)) or not 0 < wf <= 1:
                        raise ConfigError(f"{p}: quota.warn_fraction must be a number in (0, 1], got {_kind(wf)}")
                    c.warn_fraction = float(wf)
            for slot in (*CHOOSABLE, "sync"):
                if slot in d:
                    v = d[slot]
                    # only a missing or null config means empty; false, [], 0 or "" is refused, never read as {}
                    if v is not None and not (isinstance(v, dict) and isinstance(v.get("adapter"), str)
                                              and set(v) <= {"adapter", "config"}
                                              and (v.get("config") is None or isinstance(v["config"], dict))):
                        raise ConfigError(f"{p}: {slot} must be {{adapter: <name>, config: {{...}}}}: {_slot_problem(v)}")
                    cfg = v.get("config") if v is not None else None
                    setattr(c, slot, None if v is None else SlotChoice(v["adapter"], {} if cfg is None else cfg))
        if os.environ.get("RPLAT_QUOTA_BYTES"):
            try:
                c.cap_bytes = _cap(int(os.environ["RPLAT_QUOTA_BYTES"]), "RPLAT_QUOTA_BYTES")
            except ValueError:
                raise ConfigError(f"RPLAT_QUOTA_BYTES must be a whole number of bytes, got "
                                  f"{os.environ['RPLAT_QUOTA_BYTES']!r}") from None
        for slot in CHOOSABLE:
            env = os.environ.get(f"RPLAT_{slot.upper()}")
            if env:
                cur = getattr(c, slot)
                setattr(c, slot, SlotChoice(env, cur.config if cur is not None and cur.adapter == env else {}))
        if create_home:
            try:
                c.home.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                # a home set in the file is a value from the file: name the file, not the path
                where = f"{home_from}: home" if home_from else f"home {c.home}"
                raise ConfigError(f"{where}: cannot create it: {e.strerror or type(e).__name__}") from None
        return c
