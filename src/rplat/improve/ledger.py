"""The cost ledger: every job's estimate and actual, against a total cap and a per-job ask threshold.

Data shape:

- **Settings** (``SpendPolicy``), from the ``spend`` section of ``<home>/improve.yaml``::

      spend:
        currency: USD        # one currency per ledger
        total_cap: "50.00"   # money: a quoted string of plain digits, never a YAML number
        ask_above: "5.00"    # a job estimated above this needs a person's yes

  No file or no ``total_cap``: the cap is 0, so no paid job runs until a cap is set. No ``ask_above``: $5.00 (Chi's
  rule, one paid run per PR at $5 or less). A blank, negative, NaN, float or malformed value is a named problem, and
  every paid job is refused while it stands. A job estimated at 0 (local compute) is not paid and still runs.
- **Rows.** A ledger is the ``CostEntry`` records of one workspace, in a sequence: row ``n`` has the id
  ``derived_id("cost", workspace, "ledger", n)``. Its ``note`` is canonical JSON naming its place and links:
  ``{"seq": n}`` for an estimate (plus the approval request and approval when it needed a yes), and
  ``{"seq": n, "against": <estimate id>}`` for an actual. One actual per estimate. Amounts are ``Decimal`` in whole
  cents, in the ledger's one currency.
- **Append-only, under one lock.** An append reads every row, decides (cap, threshold, the link), then inserts row
  ``n`` with ``put_if_unmoved``: one transaction under the database's write lock that inserts only if row ``n`` is
  still free and every row read is still at version 1. So the cap check and the job start (its estimate row) are one
  step: of two jobs that each fit only alone, one commits and the other reads again and is refused. A row that was
  ever changed (version above 1), a gap in the sequence, a ``CostEntry`` outside the sequence or a row whose note
  does not parse makes the ledger refuse every append and every paid job, by name.
- **Spend.** A job counts its actual once recorded, else its estimate. ``committed`` is the sum; a paid job is
  admitted only if ``committed + estimate <= total_cap``.
- **A yes.** A job estimated above ``ask_above`` is admitted only with a recorded approval (``spend_approved`` event)
  given by a signed-in person whose role holds ``train:run`` in the workspace (``rplat.api.auth.Access``, read fresh).
  An agent key never gives it; neither does a setting, a flag or an environment variable: the only way to write one
  is ``approve`` with a login token. The approval names the request and the exact amount, is checked again when the
  job is admitted (the member still a live person holding the role), and is used once. A request a job already
  used takes no further yes (``request_used``): the ledger is read and the approval written in one step, so a yes
  racing the job that uses the request is refused, never recorded. With no login configured, or
  no one signed in, approval is refused by name (``no_signed_in_member``); a local owner for a plain home is the
  ``Approver`` seam (B12).
- **Settled by hand** (``Ledger.settle``, ``rplat ledger settle``): an estimate nothing else will settle (its job was
  killed before it recorded its actual, or its cost cannot be told) gets its actual from a person, with a reason,
  named in the note (``"settled": {"by", "asked_by", "reason", "estimate"}``). At or above the estimate it frees
  nothing, so any member may; below it frees money, so it takes a person signed in with ``train:run``, as a yes
  does. An estimate a compute job admitted names its run and attempt in its note (``{"seq", "run_id",
  "attempt"}``) and is settled through ``rplat jobs close``, which checks the run first.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import yaml

from rplat import yamlfile

CONFIG_FILE = "improve.yaml"
CONFIG_SECTIONS = frozenset({"spend", "regression"})
SPEND_KEYS = frozenset({"currency", "total_cap", "ask_above"})
CURRENCY = "USD"
CENT = Decimal("0.01")
DEFAULT_TOTAL_CAP = Decimal("0.00")  # no paid job until a cap is set
DEFAULT_ASK_ABOVE = Decimal("5.00")  # Chi's standing rule: one paid run per PR at $5 or less
MAX_MONEY = Decimal("1000000.00")
APPROVE_PERMISSION = "train:run"  # the role that runs training says yes to its cost; a person only
REQUEST_EVENT = "spend_approval_requested"
APPROVAL_EVENT = "spend_approved"
_TRIES = 16
_PLAIN_MONEY = re.compile(r"[0-9]{1,16}(\.[0-9]{1,2})?", re.ASCII)


class SpendRefused(ValueError):
    """A job the ledger does not admit, or a ledger it cannot trust. ``reasons`` names each problem."""

    def __init__(self, reasons: str | list[str] | tuple[str, ...]):
        self.reasons = (reasons,) if isinstance(reasons, str) else tuple(reasons)
        super().__init__("; ".join(self.reasons))


class ApprovalNeeded(SpendRefused):
    """The job is estimated above the ask threshold and has no usable yes. ``request_id`` names the request a
    person approves (``rplat ledger approve``); the job starts only after that."""

    def __init__(self, reasons: str | list[str], request_id: str):
        super().__init__(reasons)
        self.request_id = request_id


class ApprovalRefused(PermissionError):
    """An approval that was not given. ``code`` names why: ``no_signed_in_member``, ``not_signed_in``,
    ``login_unavailable`` (the login service cannot be asked now), ``agent_cannot_approve``, ``missing_role``, ``not_a_member``, ``no_such_request``, ``request_used`` (a job
    already used the request), ``ledger_unreadable`` (the ledger does not check out, so whether it was used is
    unknown), ``ledger_busy`` (the ledger moved on every try, so the yes was not written)."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


# ---------------------------------------------------------------- money and settings


def money(v: Any, what: str) -> Decimal:
    """``v`` as exact money in whole cents. A plain decimal string (ASCII digits, at most two decimals: ``"12.50"``,
    ``"7"``, nothing around them) or a whole number only: a float, bool, blank, whitespace or control character,
    sign, exponent, underscore, non-ASCII digit, NaN, infinity, a negative amount, more than two decimals or more
    than ``MAX_MONEY`` is refused with ``what`` named. Every refusal is a ``ValueError``, never an arithmetic error.
    Money settings take strings only (``SpendPolicy.from_dict``)."""
    if isinstance(v, bool) or v is None or isinstance(v, float):
        raise ValueError(f"{what} must be money written as a string such as \"12.50\" or a whole number, got {v!r}")
    if isinstance(v, Decimal):
        d = v
    elif isinstance(v, int):
        if v < 0:
            raise ValueError(f"{what} {v!r} is negative")
        if v > MAX_MONEY:
            raise ValueError(f"{what} {v!r} is above {MAX_MONEY}")
        d = Decimal(v)
    elif isinstance(v, str):
        s = v  # never stripped: anything around the digits is refused, not trimmed
        if not s.strip():
            raise ValueError(f"{what} is blank")
        if s.lstrip("+-").lower() in ("nan", "snan", "inf", "infinity"):
            raise ValueError(f"{what} {v!r} is not a finite amount")
        if s.startswith("-"):
            raise ValueError(f"{what} {v!r} is negative")
        if not _PLAIN_MONEY.fullmatch(s):
            raise ValueError(f"{what} {v!r} is not an amount of money written as plain digits with at most two "
                             "decimals, such as \"12.50\"")
        d = Decimal(s)
    else:
        raise ValueError(f"{what} must be money written as a string or a whole number, got {type(v).__name__}")
    if not d.is_finite():
        raise ValueError(f"{what} {v!r} is not a finite amount")
    if d.is_signed():
        raise ValueError(f"{what} {v!r} is negative")
    if d > MAX_MONEY:  # before any arithmetic: a huge exponent must not reach quantize
        raise ValueError(f"{what} {v!r} is above {MAX_MONEY}")
    if d != d.quantize(CENT):
        raise ValueError(f"{what} {v!r} has more than two decimals (whole cents only)")
    return d.quantize(CENT)


def config_path(home: str | Path, path: str | Path | None = None) -> Path:
    return Path(path) if path is not None else Path(home) / CONFIG_FILE


def read_config(path: str | Path) -> dict[str, Any] | None:
    """The improve settings file as a mapping, None when there is no file. A file that does not read, does not
    parse, is not a mapping or has an unknown section raises ``ValueError`` naming it."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        d = yamlfile.load(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as e:
        raise ValueError(f"{p}: cannot read the improve settings: {' '.join(str(e).split())}") from None
    d = {} if d is None else d
    if not isinstance(d, dict):
        raise ValueError(f"{p}: must be a mapping of sections, got {type(d).__name__}")
    unknown = sorted(set(map(str, d)) - CONFIG_SECTIONS)
    if unknown:
        raise ValueError(f"{p}: unknown sections {unknown}; known: {sorted(CONFIG_SECTIONS)}")
    for k, v in d.items():
        if v is not None and not isinstance(v, dict):
            raise ValueError(f"{p}: section {k} must be a mapping, got {type(v).__name__}")
    return d


@dataclass(frozen=True)
class SpendPolicy:
    """The cap, the ask threshold and the currency. ``problems`` non-empty: every paid job is refused by name."""

    total_cap: Decimal | None
    ask_above: Decimal | None
    currency: str = CURRENCY
    problems: tuple[str, ...] = ()
    source: str = "defaults"

    @classmethod
    def from_dict(cls, d: Any, source: str = "settings") -> "SpendPolicy":
        if d is None:
            return cls(DEFAULT_TOTAL_CAP, DEFAULT_ASK_ABOVE, CURRENCY, (), f"{source} (no spend section: defaults)")
        if not isinstance(d, Mapping):
            return cls(None, None, CURRENCY, (f"{source}: spend must be a mapping",), source)
        problems = []
        unknown = sorted(set(map(str, d)) - SPEND_KEYS)
        if unknown:
            problems.append(f"{source}: spend has unknown keys {unknown}; known: {sorted(SPEND_KEYS)}")
        cur = d.get("currency", CURRENCY)
        if not (isinstance(cur, str) and len(cur) == 3 and cur.isascii() and cur.isalpha() and cur.isupper()):
            problems.append(f"{source}: spend.currency must be a three-letter code such as USD, got {cur!r}")
            cur = CURRENCY
        vals: dict[str, Decimal | None] = {}
        for k, default in (("total_cap", DEFAULT_TOTAL_CAP), ("ask_above", DEFAULT_ASK_ABOVE)):
            if k not in d:
                vals[k] = default
                continue
            if not isinstance(d[k], str):  # YAML reads 20:00, 017, 0x14 and 1_000 as numbers: never guess
                vals[k] = None
                problems.append(f"{source}: spend.{k} must be a quoted string of plain digits such as \"20.00\", "
                                f"got the YAML {type(d[k]).__name__} {d[k]!r}")
                continue
            try:
                vals[k] = money(d[k], f"{source}: spend.{k}")
            except ValueError as e:
                vals[k] = None
                problems.append(str(e))
        return cls(vals["total_cap"], vals["ask_above"], cur, tuple(problems), source)

    @classmethod
    def load(cls, home: str | Path, path: str | Path | None = None) -> "SpendPolicy":
        p = config_path(home, path)
        try:
            d = read_config(p)
        except ValueError as e:
            return cls(None, None, CURRENCY, (str(e),), str(p))
        if d is None:
            return cls(DEFAULT_TOTAL_CAP, DEFAULT_ASK_ABOVE, CURRENCY, (), f"{p} (no file: defaults)")
        return cls.from_dict(d.get("spend"), str(p))

    def paid_problems(self) -> list[str]:
        out = list(self.problems)
        if self.total_cap is None and not out:
            out.append("no total cap is set")
        if self.ask_above is None and not out:
            out.append("no ask threshold is set")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"currency": self.currency, "total_cap": _s(self.total_cap), "ask_above": _s(self.ask_above),
                "problems": list(self.problems), "source": self.source}


def _s(d: Decimal | None) -> str | None:
    return None if d is None else str(d.quantize(CENT))


# ---------------------------------------------------------------- estimates


@dataclass(frozen=True)
class Estimate:
    """What a job is expected to cost, before it runs. ``basis`` says how it was made (measured or a guess)."""

    amount: Decimal
    currency: str
    provider: str
    resource: str
    basis: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", money(self.amount, "estimate"))
        for k in ("currency", "provider", "resource", "basis"):
            v = getattr(self, k)
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"estimate {k} must be a non-empty string, got {v!r}")

    @property
    def paid(self) -> bool:
        return self.amount > 0

    def to_dict(self) -> dict[str, Any]:
        return {"amount": _s(self.amount), "currency": self.currency, "provider": self.provider,
                "resource": self.resource, "basis": self.basis}


# ---------------------------------------------------------------- approvals


class Approver(Protocol):
    """Who says yes to a job above the threshold. ``approval`` gives the ``spend_approved`` event, unsaved, or raises
    ``ApprovalRefused``; ``approve`` (the module function) writes it under the ledger's lock. ``SignedInApprover``
    is the only one today. B12's local owner of a plain home (``rplat.api.local_owner``, merged for rights
    decisions) would plug in here, if it is to approve spend."""

    def approval(self, meta: Any, request: Any) -> Any: ...

    def person(self, meta: Any, workspace_id: str) -> dict[str, Any]:
        """The person saying yes now (member id, login subject, roles), or ``ApprovalRefused``: a hand settlement
        below an estimate (``Ledger.settle``) needs one."""
        ...


class NoSignedInMember:
    """A plain local home with no login, or nobody signed in: nobody can say yes, so approval is refused by name.
    The seam for B12's local owner: an ``Approver`` that proves the owner is at this machine."""

    def __init__(self, why: str = "no login is configured and nobody is signed in"):
        self.why = why

    def approval(self, meta: Any, request: Any) -> Any:
        raise ApprovalRefused("no_signed_in_member", f"{self.why}: a yes above the ask threshold needs a person "
                              "signed in (rplat login). B12's local owner decides rights, and is not a spend approver here yet")


    def person(self, meta: Any, workspace_id: str) -> dict[str, Any]:
        raise ApprovalRefused("no_signed_in_member", f"{self.why}: settling an estimate below what it admitted "
                              "needs a person signed in (rplat login)")


class SignedInApprover:
    """A yes from the person behind ``token``: authorized through A13's ``Access`` with ``train:run`` in the
    request's workspace, read fresh past every cache. An agent key is refused whatever its roles."""

    def __init__(self, access: Any, token: str | None):
        self.access, self.token = access, token

    def person(self, meta: Any, workspace_id: str) -> dict[str, Any]:
        """The person behind ``token``, read fresh, holding ``train:run`` in ``workspace_id``: their member id,
        login subject and roles. Refused (``ApprovalRefused``) for an agent key, no sign-in, no membership or role."""
        from rplat.api.auth import Forbidden, NotFound
        from rplat.slots.base import AuthError, LoginUnavailable

        if self.access is None:
            raise ApprovalRefused("no_signed_in_member", "no login is configured and nobody is signed in")
        if not isinstance(self.token, str) or not self.token.strip():
            raise ApprovalRefused("not_signed_in", "nobody is signed in: run rplat login")
        try:
            ident = self.access.identify(self.token, fresh=True)
        except AuthError as e:
            raise ApprovalRefused("not_signed_in", f"the login was refused: {e}") from None
        except LoginUnavailable as e:
            raise ApprovalRefused("login_unavailable", f"the login service cannot be asked now: {e}") from None
        if ident.kind != "person":
            raise ApprovalRefused("agent_cannot_approve", "an agent key never approves spend: a person says yes")
        try:
            p = self.access.authorize(self.token, workspace_id, APPROVE_PERMISSION, fresh=True)
        except NotFound:
            raise ApprovalRefused("not_a_member", f"not a member of workspace {workspace_id}") from None
        except Forbidden as e:
            raise ApprovalRefused("missing_role", f"{APPROVE_PERMISSION} is needed to approve spend: {e}") from None
        except AuthError as e:
            raise ApprovalRefused("not_signed_in", f"the login was refused: {e}") from None
        except LoginUnavailable as e:
            raise ApprovalRefused("login_unavailable", f"the login service cannot be asked now: {e}") from None
        if p.kind != "person":
            raise ApprovalRefused("agent_cannot_approve", "an agent key never approves spend: a person says yes")
        return {"member_id": p.member_id, "subject": p.subject, "roles": list(p.roles)}

    def approval(self, meta: Any, request: Any) -> Any:
        from rplat.schema import Event

        if self.access is None:
            return NoSignedInMember().approval(meta, request)
        who = self.person(meta, request.workspace_id)
        d = request.data
        return Event(workspace_id=request.workspace_id, type=APPROVAL_EVENT, data={
            "request_id": request.id, "amount": d["amount"], "currency": d["currency"], **who})


def approver_for(access: Any, token: str | None) -> Any:
    """The approver for this caller: nobody (refused by name) without a login or a token."""
    if access is None:
        return NoSignedInMember()
    if not token:
        return NoSignedInMember("nobody is signed in")
    return SignedInApprover(access, token)


def request_approval(meta: Any, workspace_id: str, estimate: Estimate, *, requested_by: str,
                     context: Mapping[str, Any] | None = None) -> Any:
    """Record that a job estimated above the threshold waits for a yes. Returns the request event."""
    from rplat.schema import Event

    return meta.put(Event(workspace_id=workspace_id, type=REQUEST_EVENT, severity="warn", data={
        **estimate.to_dict(), "requested_by": requested_by, "context": dict(context or {})}))


def approve(meta: Any, approver: Any, request_id: str, workspace_id: str) -> Any:
    """A person's yes to request ``request_id``, given by ``approver`` and written only if no job has used the
    request: the ledger is read, checked and pinned in the same ``put_if_unmoved`` that writes the approval, so a job
    admitted meanwhile makes it read again and refuse. Refused (``ApprovalRefused``) for an unknown request, one in
    another workspace, one a job already used (``request_used``), or a ledger that does not check out."""
    from rplat.schema import Event
    from rplat.store.integrity import StaleVersion

    req = meta.try_get(Event, request_id)
    if req is None or req.type != REQUEST_EVENT or req.workspace_id != workspace_id:
        raise ApprovalRefused("no_such_request", f"no spend approval request {request_id} in {workspace_id}")
    currency = req.data.get("currency")
    ledger = Ledger(meta, workspace_id, SpendPolicy(None, None, currency if isinstance(currency, str) else ""))
    def unused() -> Any:
        try:
            st = ledger.state()
        except SpendRefused as e:
            raise ApprovalRefused("ledger_unreadable", f"whether request {request_id} was already used cannot be "
                                  f"read: {e}") from None
        used = next((r for r in st.rows if r.request_id == request_id), None)
        if used is not None:
            raise ApprovalRefused("request_used", f"request {request_id} was already used by the job of ledger row "
                                  f"{used.seq} ({used.entry.id}): a yes is for one job, and a new job asks again")
        return st

    for _ in range(_TRIES):
        st = unused()
        ev = approver.approval(meta, req)
        try:
            return meta.put_if_unmoved(ev, st.versions)
        except StaleVersion:
            continue
    unused()  # read once more, so the refusal says what is true now (used, unreadable, or only busy)
    raise ApprovalRefused("ledger_busy", f"the ledger moved on every one of {_TRIES} tries: request {request_id} "
                          "is not approved; try again")


def approvals_of(meta: Any, request: Any) -> list[Any]:
    from rplat.schema import Event

    return [e for e in meta.find(Event, type=APPROVAL_EVENT)
            if e.workspace_id == request.workspace_id and e.data.get("request_id") == request.id]


def _approval_problems(meta: Any, approval: Any, request: Any, estimate: Estimate,
                       pins: dict[tuple[str, str], int | None] | None = None) -> list[str]:
    """Why ``approval`` is not a usable yes for ``estimate`` now: another request or amount, or its member is no
    longer a live person holding a role with ``train:run`` in the workspace.

    Membership is read at a settled version of the workspace's membership log (A13), so a change committed and not
    yet applied counts. With ``pins`` the rows read (the workspace at that version, the member, its roles) are added
    to it, for the caller's conditional write: a change to any of them between this read and the write makes the
    write fail and the caller read again."""
    pins = {} if pins is None else pins
    out = []
    d, r = approval.data, request.data
    if approval.type != APPROVAL_EVENT or approval.workspace_id != request.workspace_id:
        return [f"{approval.id} is not an approval in workspace {request.workspace_id}"]
    if d.get("request_id") != request.id:
        out.append(f"approval {approval.id} is for another request")
    want = estimate.to_dict()
    for k in ("amount", "currency"):
        if d.get(k) != want[k] or r.get(k) != want[k]:
            out.append(f"approval {approval.id}: {k} {d.get(k)!r} is not the job's {want[k]!r}")
    for k in ("provider", "resource"):
        if r.get(k) != want[k]:
            out.append(f"request {request.id}: {k} {r.get(k)!r} is not the job's {want[k]!r}")
    return out + _person_problems(meta, request.workspace_id, d.get("member_id"), d.get("subject"),
                                  f"approval {approval.id}", pins)


def _person_problems(meta: Any, ws: str, mid: Any, subject: Any, label: str,
                     pins: dict[tuple[str, str], int | None]) -> list[str]:
    """Why member ``mid`` is not now a live person signed in as ``subject`` holding a role with ``train:run`` in
    ``ws``. The rows read (the workspace's membership at a settled version, the member, its roles) go into ``pins``
    for the caller's conditional write."""
    from rplat.api.auth import ROLE_PERMISSIONS
    from rplat.api.membership_log import WorkspaceLog
    from rplat.schema import Member, Role, Workspace

    out = []
    try:
        pins[(Workspace.record_kind(), ws)] = WorkspaceLog(meta).head(ws)
    except (KeyError, LookupError, RuntimeError) as e:
        return [f"{label}: the membership of workspace {ws} cannot be read settled ({e})"]
    m, mv = None, None
    if isinstance(mid, str) and meta.try_get(Member, mid) is not None:
        m, mv = meta.get_versioned(Member, mid)
        pins[(Member.record_kind(), mid)] = mv
    if m is None or m.workspace_id != ws:
        return [f"{label}: its member is not in the workspace"]
    if m.kind != "person":
        out.append(f"{label}: member {m.id} is an agent; an agent never approves spend")
    if m.login_subject is None or m.login_subject != subject:
        out.append(f"{label}: member {m.id} is no longer signed in as the person who approved")
    roles = []
    for x in meta.find(Role, member_id=m.id):
        if x.workspace_id == m.workspace_id:
            x, rv = meta.get_versioned(Role, x.id)
            pins[(Role.record_kind(), x.id)] = rv
            if x.member_id == m.id:
                roles.append(x)
    if not any(APPROVE_PERMISSION in ROLE_PERMISSIONS.get(x.name, frozenset()) for x in roles):
        out.append(f"{label}: member {m.id} no longer holds a role with {APPROVE_PERMISSION}")
    return out


# ---------------------------------------------------------------- the ledger


class _Nothing(Exception):
    """Nothing to write (``record_shortfall``: nothing is short)."""


def row_id(workspace_id: str, seq: int) -> str:
    from rplat.schema import derived_id

    return derived_id("cost", workspace_id, "ledger", str(seq))


def _note(d: Mapping[str, Any]) -> str:
    return json.dumps(dict(d), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Row:
    seq: int
    entry: Any  # CostEntry
    against: str | None = None  # an actual: the estimate it is recorded against
    request_id: str | None = None
    approval_id: str | None = None
    #: An estimate admitted for a compute job's attempt (``rplat.improve.jobs``): the run and attempt it is for.
    run_id: str | None = None
    attempt: int | None = None
    #: An actual settled by hand (``Ledger.settle``): who settled it and why.
    settled: dict[str, Any] | None = None
    #: A shortfall (``Ledger.record_shortfall``): an actual that adds to this earlier actual of the same estimate.
    adds_to: str | None = None


@dataclass
class LedgerState:
    """Every row as read, the version of each (for the append's check), and what they add up to."""

    rows: list[Row]
    versions: dict[tuple[str, str], int | None] = field(default_factory=dict)

    def estimates(self) -> list[Row]:
        return [r for r in self.rows if r.entry.kind == "estimate"]

    def actual_of(self, estimate_id: str) -> Row | None:
        """The estimate's actual (its first; a shortfall adds to it and is counted in ``actuals_total``)."""
        return next((r for r in self.rows if r.against == estimate_id and r.adds_to is None), None)

    def charged(self, estimate_id: str) -> Decimal:
        """Everything recorded against the estimate: its actual and any shortfalls."""
        return sum((r.entry.amount for r in self.rows if r.against == estimate_id), Decimal("0.00"))

    @property
    def actuals_total(self) -> Decimal:
        return sum((r.entry.amount for r in self.rows if r.entry.kind == "actual"), Decimal("0.00"))

    @property
    def outstanding(self) -> Decimal:
        """Estimates whose actual is not recorded yet."""
        return sum((r.entry.amount for r in self.estimates() if self.actual_of(r.entry.id) is None),
                   Decimal("0.00"))

    @property
    def committed(self) -> Decimal:
        """What the cap is checked against: each job's actual once recorded, else its estimate."""
        return (self.actuals_total + self.outstanding).quantize(CENT)


class Ledger:
    """One workspace's cost ledger over a meta store with row versions (``get_versioned``, ``put_if_unmoved``)."""

    def __init__(self, meta: Any, workspace_id: str, policy: SpendPolicy):
        self.meta, self.workspace_id, self.policy = meta, workspace_id, policy
        self._before_commit: Callable[[], None] | None = None  # test seam: runs between the read and the append

    def _store_problems(self) -> list[str]:
        missing = [m for m in ("get_versioned", "put_if_unmoved") if not callable(getattr(self.meta, m, None))]
        return [f"meta store {type(self.meta).__name__} has no {missing}: it cannot append to the ledger under one "
                "lock"] if missing else []

    def state(self) -> LedgerState:
        """Every row, checked: contiguous, never changed, every note parsed, one currency, each actual against an
        estimate of this ledger with at most one actual each. Any problem raises ``SpendRefused``."""
        from rplat.schema import CostEntry, is_id

        if bad := self._store_problems():
            raise SpendRefused(bad)
        found = {e.id: e for e in self.meta.find(CostEntry) if e.workspace_id == self.workspace_id}
        rows: list[Row] = []
        versions: dict[tuple[str, str], int | None] = {}
        problems: list[str] = []
        seq = 0
        while (rid := row_id(self.workspace_id, seq)) in found:
            try:
                entry, version = self.meta.get_versioned(CostEntry, rid)
            except KeyError:
                break
            versions[(CostEntry.record_kind(), rid)] = version
            if version != 1:
                problems.append(f"ledger row {seq} ({rid}) was changed after it was written (version {version}): "
                                "the ledger is append-only")
            try:
                note = json.loads(entry.note)
                if not isinstance(note, dict) or note.get("seq") != seq:
                    raise ValueError("note does not name this row's place")
            except ValueError as e:
                problems.append(f"ledger row {seq} ({rid}): its note does not parse ({e})")
                note = {}
            if entry.currency != self.policy.currency:
                problems.append(f"ledger row {seq} is in {entry.currency}, the ledger in {self.policy.currency}")
            against = note.get("against") if entry.kind == "actual" else None
            if entry.kind == "actual" and not isinstance(against, str):
                problems.append(f"ledger row {seq} is an actual that names no estimate")
            run_id, attempt = note.get("run_id"), note.get("attempt")
            if ("run_id" in note or "attempt" in note) and not (
                    entry.kind == "estimate" and is_id(run_id, "job") and isinstance(attempt, int)
                    and not isinstance(attempt, bool) and attempt >= 1):
                problems.append(f"ledger row {seq} names a run and attempt it cannot be for ({run_id!r}, {attempt!r})")
            settled = note.get("settled")
            if settled is not None and not (entry.kind == "actual" and isinstance(settled, dict)):
                problems.append(f"ledger row {seq}: its hand settlement does not read")
            adds_to = note.get("adds_to")
            if adds_to is not None and not (entry.kind == "actual" and isinstance(adds_to, str)):
                problems.append(f"ledger row {seq}: the actual it adds to does not read")
            rows.append(Row(seq, entry, against, note.get("request_id"), note.get("approval_id"), run_id, attempt,
                            settled, adds_to if isinstance(adds_to, str) else None))
            seq += 1
        versions[(CostEntry.record_kind(), row_id(self.workspace_id, seq))] = None  # the free slot
        stray = sorted(set(found) - {r.entry.id for r in rows})
        if stray:
            problems.append(f"cost entries {stray[:3]} are not in the ledger sequence: every cost goes through the "
                            "ledger")
        by_id = {r.entry.id: r for r in rows}
        seen: set[str] = set()
        for r in rows:
            if r.entry.kind != "actual" or not isinstance(r.against, str):
                continue
            est = by_id.get(r.against)
            if est is None or est.entry.kind != "estimate" or est.seq >= r.seq:
                problems.append(f"ledger row {r.seq} is an actual against {r.against}, which is no earlier estimate")
            if r.adds_to is not None:  # a shortfall: names the estimate's first actual, an earlier row
                first = by_id.get(r.adds_to)
                if first is None or first.seq >= r.seq or first.against != r.against or first.adds_to is not None:
                    problems.append(f"ledger row {r.seq} adds to {r.adds_to}, which is not the first actual of "
                                    f"{r.against}")
                continue
            if r.against in seen:
                problems.append(f"estimate {r.against} has two actuals")
            seen.add(r.against)
        if problems:
            raise SpendRefused(problems)
        return LedgerState(rows, versions)

    def _append(self, make: Callable[[LedgerState, int, dict], Any]) -> Any:
        """Read the ledger, let ``make`` decide (it raises to refuse) and build row ``n``, then insert it only if
        nothing moved: the ledger rows and every row ``make`` pinned (an approver's membership). One step under the
        store's write lock. A writer that lost reads again and decides again."""
        from rplat.store.integrity import StaleVersion

        for _ in range(_TRIES):
            st = self.state()
            pins: dict[tuple[str, str], int | None] = {}
            entry = make(st, len(st.rows), pins)
            if self._before_commit is not None:
                self._before_commit()
            try:
                self.meta.put_if_unmoved(entry, {**pins, **st.versions})
                return entry
            except StaleVersion:
                continue
        raise SpendRefused(f"the ledger moved on every one of {_TRIES} tries: nothing was recorded")

    def admit(self, estimate: Estimate, *, requested_by: str, request: Any = None, approval: Any = None,
              run: tuple[str, int] | None = None) -> Any:
        """Record the job's estimate: its start in the ledger. Refused (``SpendRefused``) when the estimate is in
        another currency, the settings have a problem for a paid job, it would pass the cap, or it is above the
        ask threshold without a usable approval of ``request``. The cap and threshold are checked in the same
        step that writes the row. ``run`` (a compute run id and attempt number) is written into the row's note, in
        the same step, so the attempt's estimate is found even if its runner dies before it journals the attempt."""
        from rplat.schema import CostEntry, is_id

        if run is not None and not (isinstance(run, tuple) and len(run) == 2 and is_id(run[0], "job")
                                    and isinstance(run[1], int) and not isinstance(run[1], bool) and run[1] >= 1):
            raise SpendRefused(f"run {run!r} is not a run id and attempt number")

        def make(st: LedgerState, seq: int, pins: dict) -> Any:
            problems = self._fit_problems(st, estimate)
            note: dict[str, Any] = {"seq": seq}
            if run is not None:
                note.update(run_id=run[0], attempt=run[1])
            if estimate.paid:
                if not problems and estimate.amount > self.policy.ask_above:
                    problems += self._yes_problems(st, estimate, request, approval, pins)
                    if not problems:
                        note.update(request_id=request.id, approval_id=approval.id)
            if problems:
                raise SpendRefused(problems)
            return CostEntry(id=row_id(self.workspace_id, seq), workspace_id=self.workspace_id, kind="estimate",
                             amount=estimate.amount, currency=estimate.currency, provider=estimate.provider,
                             resource=estimate.resource, basis=estimate.basis, recorded_by=requested_by,
                             note=_note(note))

        return self._append(make)

    def _fit_problems(self, st: LedgerState, estimate: Estimate) -> list[str]:
        problems = []
        if estimate.currency != self.policy.currency:
            problems.append(f"the estimate is in {estimate.currency}, the ledger in {self.policy.currency}")
        if estimate.paid:
            problems += [f"paid job refused: {p}" for p in self.policy.paid_problems()]
            if not problems:
                after = st.committed + estimate.amount
                if after > self.policy.total_cap:
                    problems.append(
                        f"would pass the cap: {_s(st.committed)} committed + {_s(estimate.amount)} estimated = "
                        f"{_s(after)}, above the total cap {_s(self.policy.total_cap)} {self.policy.currency}")
        return problems

    def fits(self, estimate: Estimate) -> list[str]:
        """Why ``estimate`` could not be admitted whatever anyone approves (currency, settings, cap), as of now.
        Advisory, for asking nobody to approve a job that cannot run: ``admit`` checks again under the lock."""
        return self._fit_problems(self.state(), estimate)

    def _yes_problems(self, st: LedgerState, estimate: Estimate, request: Any, approval: Any,
                      pins: dict) -> list[str]:
        above = (f"estimated {_s(estimate.amount)} {estimate.currency}, above the ask threshold "
                 f"{_s(self.policy.ask_above)}")
        if request is None or approval is None:
            return [f"{above}: it needs a person's yes first"]
        if request.workspace_id != self.workspace_id or request.type != REQUEST_EVENT:
            return [f"{above}: {request.id} is not a spend approval request of this workspace"]
        if any(r.approval_id == approval.id for r in st.rows):
            return [f"{above}: approval {approval.id} was already used by another job"]
        if any(r.request_id == request.id for r in st.rows):  # one request, one job: a second yes is no new budget
            return [f"{above}: request {request.id} was already used by a job; a new job asks again"]
        return [f"{above}: {p}" for p in _approval_problems(self.meta, approval, request, estimate, pins)]

    def record_actual(self, estimate_id: str, amount: Any, *, recorded_by: str | None,
                      training_job_id: str | None = None, note: str = "") -> Any:
        """Record what the job behind ``estimate_id`` cost. One actual per estimate."""
        from rplat.schema import CostEntry

        amt = money(amount, "actual")

        def make(st: LedgerState, seq: int, pins: dict) -> Any:
            est = next((r for r in st.rows if r.entry.id == estimate_id), None)
            if est is None or est.entry.kind != "estimate":
                raise SpendRefused(f"no estimate {estimate_id} in this ledger")
            if st.actual_of(estimate_id) is not None:
                raise SpendRefused(f"estimate {estimate_id} already has its actual")
            d = {"seq": seq, "against": estimate_id}
            if note:
                d["why"] = note
            return CostEntry(id=row_id(self.workspace_id, seq), workspace_id=self.workspace_id, kind="actual",
                             amount=amt, currency=est.entry.currency, provider=est.entry.provider,
                             resource=est.entry.resource, basis=f"actual against {estimate_id}",
                             training_job_id=training_job_id, recorded_by=recorded_by, note=_note(d))

        return self._append(make)

    def record_shortfall(self, estimate_id: str, total: Any, *, recorded_by: str | None,
                         training_job_id: str | None = None, note: str = "") -> Any:
        """The provider charged ``total`` for the job behind ``estimate_id``, more than is recorded against it (an
        actual settled by hand, or recorded before the provider's figure was in): record the difference as an actual
        that adds to the first. None when nothing is short. Like any actual, never refused by the cap: it happened."""
        from rplat.schema import CostEntry

        want = money(total, "provider charge")
        out: list[Any] = [None]

        def make(st: LedgerState, seq: int, pins: dict) -> Any:
            first = st.actual_of(estimate_id)
            if first is None:
                raise SpendRefused(f"estimate {estimate_id} has no actual to add to")
            short = want - st.charged(estimate_id)
            if short <= 0:
                raise _Nothing()
            d = {"seq": seq, "against": estimate_id, "adds_to": first.entry.id,
                 "why": (note or f"the provider charged {_s(want)}, {_s(short)} more than recorded")[:400]}
            return CostEntry(id=row_id(self.workspace_id, seq), workspace_id=self.workspace_id, kind="actual",
                             amount=short, currency=first.entry.currency, provider=first.entry.provider,
                             resource=first.entry.resource, basis=f"shortfall against {estimate_id}",
                             training_job_id=training_job_id, recorded_by=recorded_by, note=_note(d))

        try:
            out[0] = self._append(make)
        except _Nothing:
            pass
        return out[0]

    def settle(self, estimate_id: str, amount: Any, *, reason: str, member_id: str, approver: Any = None,
               run: tuple[str, int] | None = None) -> Any:
        """Close a stranded estimate by hand: record its actual at ``amount``, named in the ledger as settled by
        ``member_id`` for ``reason``. For an estimate nothing else will ever settle (its job was killed before it
        recorded its actual, or its cost cannot be told). Refused (``SpendRefused``) for no such estimate, one with
        its actual already, a blank reason, a malformed member, and an estimate admitted for a compute run's attempt
        unless ``run`` names that attempt (``rplat jobs close`` checks the run first).

        Exactly at the estimate changes nothing under the cap, so any member of this workspace may settle. Any other
        amount moves money under the cap (below frees it; above spends it, and a large one would freeze all spend), so
        it takes the same yes as spend above the threshold: ``approver.person`` (a person signed in, holding
        ``train:run`` in the workspace, read fresh and read again, pinned, in the step that writes;
        ``ApprovalRefused`` otherwise), who is then the one recorded. ``member_id`` must be a member of this
        workspace in this home."""
        from rplat.schema import CostEntry, Member, is_id

        try:
            amt = money(amount, "settled amount")
        except ValueError as e:
            raise SpendRefused(str(e)) from None
        if not isinstance(reason, str) or not reason.strip():
            raise SpendRefused("a hand settlement needs a reason")
        if not is_id(member_id, "mem"):
            raise SpendRefused(f"member {member_id!r} is not a member id (mem_...)")
        reason = " ".join(reason.split())[:400]

        def find(st: LedgerState) -> Row:
            est = next((r for r in st.rows if r.entry.id == estimate_id), None)
            if est is None or est.entry.kind != "estimate":
                raise SpendRefused(f"no estimate {estimate_id} in this ledger")
            if (act := st.actual_of(estimate_id)) is not None:
                raise SpendRefused(f"estimate {estimate_id} already has its actual (row {act.seq}, {act.entry.id})")
            if est.run_id is not None and run != (est.run_id, est.attempt):
                raise SpendRefused(f"estimate {estimate_id} is attempt {est.attempt} of run {est.run_id}: close it with "
                                   f"rplat jobs close {est.run_id} --attempt {est.attempt}, which checks the run first")
            return est

        def asker(pins: dict) -> None:
            m = self.meta.try_get(Member, member_id)
            if m is None or m.workspace_id != self.workspace_id:
                raise SpendRefused(f"member {member_id} is not a member of workspace {self.workspace_id} in this home")
            pins[(Member.record_kind(), member_id)] = self.meta.get_versioned(Member, member_id)[1]

        asker({})
        est = find(self.state())
        who: dict[str, Any] | None = None
        if amt != est.entry.amount:
            if approver is None:
                how = "below" if amt < est.entry.amount else "above"
                raise SpendRefused(f"settling {estimate_id} at {_s(amt)}, {how} its estimate {_s(est.entry.amount)}, "
                                   f"{'frees' if how == 'below' else 'spends'} money under the cap: it needs a person "
                                   "signed in (rplat login)")
            who = approver.person(self.meta, self.workspace_id)

        def make(st: LedgerState, seq: int, pins: dict) -> Any:
            e = find(st)
            asker(pins)
            if who is not None:  # the person read above, read again and pinned: a role lost before the write refuses
                problems = _person_problems(self.meta, self.workspace_id, who["member_id"], who["subject"],
                                            "settling off the estimate", pins)
                if problems:
                    raise SpendRefused(problems)
            by = who["member_id"] if who else member_id
            d = {"seq": seq, "against": estimate_id, "why": f"settled by hand: {reason}",
                 "settled": {"by": by, "asked_by": member_id, "reason": reason, "estimate": _s(e.entry.amount),
                             **({"subject": who["subject"]} if who else {})}}
            return CostEntry(id=row_id(self.workspace_id, seq), workspace_id=self.workspace_id, kind="actual",
                             amount=amt, currency=e.entry.currency, provider=e.entry.provider,
                             resource=e.entry.resource, basis=f"settled by hand against {estimate_id}",
                             training_job_id=e.entry.training_job_id, recorded_by=by, note=_note(d))

        return self._append(make)

    def summary(self) -> dict[str, Any]:
        """Spend against the cap, for ``rplat ledger``. A ledger that does not check out says why instead."""
        pol = self.policy.to_dict()
        try:
            st = self.state()
        except SpendRefused as e:
            return {"workspace_id": self.workspace_id, "settings": pol, "ok": False, "problems": list(e.reasons),
                    "rows": []}
        cap = self.policy.total_cap
        return {"workspace_id": self.workspace_id, "settings": pol, "ok": True, "problems": [],
                "committed": _s(st.committed), "actuals": _s(st.actuals_total), "outstanding": _s(st.outstanding),
                "remaining": _s(max(cap - st.committed, Decimal("0.00"))) if cap is not None else None,
                "rows": [{"seq": r.seq, "id": r.entry.id, "kind": r.entry.kind, "amount": _s(r.entry.amount),
                          "currency": r.entry.currency, "provider": r.entry.provider, "resource": r.entry.resource,
                          "basis": r.entry.basis, "against": r.against, "training_job_id": r.entry.training_job_id,
                          "request_id": r.request_id, "approval_id": r.approval_id,
                          "run_id": r.run_id, "attempt": r.attempt, "settled": r.settled, "adds_to": r.adds_to,
                          "recorded_by": r.entry.recorded_by,
                          "at": r.entry.created_at.isoformat()} for r in st.rows]}
