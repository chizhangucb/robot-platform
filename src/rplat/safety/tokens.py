"""Start tokens: proof that a person at the station gave the start (ADR 0005). Single use and expiring."""
from __future__ import annotations

import threading
from typing import Any

from rplat.schema import StartToken

#: a token is good for a short window only: a start given now is not a start for tomorrow
MAX_TOKEN_LIFETIME_NS = 120 * 1_000_000_000


class TokenLedger:
    """Which start tokens are spent. System 0 uses one per process (``SPENT``), apart from the station registry,
    so a token starts motion once in this process however many System 0 objects come and go and whatever
    ``forget_station`` drops. Across processes a token is still bounded by its short expiry."""

    def __init__(self) -> None:
        self._used: dict[str, int] = {}  # token id -> its expiry (wall ns)
        self._lock = threading.Lock()
        self._durable: Any = None  # optional shared record of spent tokens (see ``bind``)
        self._stations: dict[str, Any] = {}  # station id -> key of the store that holds its records (``own_store``)

    def bind(self, durable: Any) -> None:
        """Also keep spent tokens in ``durable`` (``is_spent(id)``, ``spend(id, expires_ns, now_ns) -> bool``, as
        the meta store's ``spent_tokens()``), so another process or a restart sees them. Memory is still checked
        first. A ``durable`` that raises makes ``consume`` raise: no start on a store that cannot be read.
        One store per process: binding a different one (its ``key`` differs) while bound raises, so an existing
        System 0 cannot end up recording spent tokens somewhere else. ``unbind`` first to change it."""
        with self._lock:
            if self._durable is not None and getattr(self._durable, "key", id(self._durable)) != getattr(
                    durable, "key", id(durable)):
                raise RuntimeError("spent start tokens are already kept in another store in this process; "
                                   "one process uses one meta store for them")
            self._durable = durable

    def unbind(self) -> None:
        self._durable = None

    def own_store(self, station_id: str, durable: Any) -> None:
        """Name the store that holds ``station_id``'s records (the meta store of the ``Platform`` the station agent
        runs on). A real arm starts only when this ledger is bound to that same store (``store_problems``). Naming
        another store later replaces it: the check then refuses until the binding matches again."""
        if not station_id:
            raise ValueError("own_store needs a station id")
        with self._lock:
            self._stations[station_id] = _key(durable)

    def store_problems(self, station_id: str | None) -> list[str]:
        """Why spent tokens for ``station_id`` would not be kept where its other processes look, or [] when they
        would: the ledger must be bound to a durable store, and that store must be the one the station named as its
        own. A second ``Platform`` on another database in one process keeps the first binding (``rplat.store
        .spent``), so its stations are refused here instead of spending tokens in the first platform's store."""
        bound = self._durable
        if bound is None:
            return ["spent start tokens are kept in memory only: a real device needs them in the station's store "
                    "(a Platform binds it)"]
        own = self._stations.get(station_id or "")
        if own is None:
            return [f"station {station_id} has not named the store that holds its records, so where its spent start "
                    "tokens are kept cannot be checked"]
        if _key(bound) != own:
            return [f"spent start tokens are kept in another store than station {station_id}'s own: this process "
                    "is bound to a different database (one process runs the stations of one store)"]
        return []

    def is_used(self, token_id: str) -> bool:
        return token_id in self._used or (self._durable is not None and bool(self._durable.is_spent(token_id)))

    def consume(self, token_id: str, expires_at_ns: int, now_ns: int) -> bool:
        """Mark it spent. False when it already was. Forgets tokens past their expiry: the expiry check refuses
        those anyway, so the ledger stays as small as the tokens still alive."""
        with self._lock:
            if token_id in self._used:
                return False
            for t in [t for t, exp in self._used.items() if exp <= now_ns]:
                del self._used[t]
            self._used[token_id] = expires_at_ns  # spent here first: a failing durable store still burns it
            if self._durable is not None and not self._durable.spend(token_id, expires_at_ns, now_ns):
                return False  # spent by another process, or before a restart
            return True

    def __len__(self) -> int:
        return len(self._used)

    def clear(self) -> None:
        """Tests only: forget every spent token and any binding. Never from code under ``src/`` (``tests/rules``)."""
        with self._lock:
            self._used.clear()
            self._durable = None
            self._stations.clear()


def _key(durable: Any) -> Any:
    """Which database a durable store is (as ``bind`` compares them)."""
    return getattr(durable, "key", id(durable))


#: every start token spent in this process, kept until it expires. Only ``reset_stations`` (tests) clears it.
SPENT = TokenLedger()


def token_problems(token: object, *, station_id: str | None, now_ns: int, ledger: TokenLedger,
                   workspace_id: str | None = None, session_id: str | None = None) -> list[str]:
    """Why ``token`` cannot start motion now, or [] when it can. Spends nothing."""
    if not isinstance(token, StartToken):
        return [f"start token must be a StartToken record, got {type(token).__name__}"]
    out = []
    if station_id is None:
        out.append("no station id to check the start token against")
    elif token.station_id != station_id:
        out.append(f"start token is for station {token.station_id}, not {station_id}")
    if workspace_id is not None and token.workspace_id != workspace_id:
        out.append(f"start token is for workspace {token.workspace_id}, not {workspace_id}")
    if session_id is not None and token.session_id is not None and token.session_id != session_id:
        out.append(f"start token is for session {token.session_id}, not {session_id}")
    if token.expires_at_ns - token.issued_at_ns > MAX_TOKEN_LIFETIME_NS:
        out.append(f"start token lives {(token.expires_at_ns - token.issued_at_ns) / 1e9:.0f} s, "
                   f"more than {MAX_TOKEN_LIFETIME_NS / 1e9:.0f} s")
    if now_ns < token.issued_at_ns:
        out.append("start token is issued in the future")
    if now_ns >= token.expires_at_ns:
        out.append("start token has expired")
    if ledger.is_used(token.id):
        out.append("start token was already used")
    return out
