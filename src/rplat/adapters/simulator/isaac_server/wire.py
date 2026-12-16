"""The Isaac server wire: how a station talks to the simulator server next to Isaac Lab.

Standard library only: this module runs on both ends, in rplat's own environment on the station and in Isaac Lab's
Python on the GPU box (where rplat's other dependencies are not installed; see ``isaac_server/__init__.py``).

Transport. A stream socket, one station at a time:

- ``tcp://127.0.0.1:PORT`` (or ``localhost``, ``[::1]``): loopback only, on both ends. A server on a rented GPU or an
  on-prem box is reached through an ssh tunnel (``ssh -N -L 8900:127.0.0.1:8900 <box>``), so the server never opens a
  public port and the link is encrypted and authenticated by ssh. Any other host is refused by name.
- ``unix:///absolute/path``: a socket file (tests; the test suite blocks TCP).

Frames. Each message is a 4 byte big-endian length, then that many bytes of UTF-8 JSON holding one object. A frame
over ``MAX_FRAME`` bytes, JSON that is not an object, and NaN or infinity anywhere are refused.

Messages. A request is ``{"wire": WIRE_VERSION, "seq": n, "op": <op>, ...}``; its reply carries the same ``seq`` and
``"ok": true`` with the op's fields, or ``"ok": false`` and ``"error"``: a sentence naming why. Ops:

- ``hello``: ``role``, ``control_hz``, ``joints`` (names in order), ``asset`` (file and sha256 of the cell's pinned
  MJCF), ``scene_digest`` (the twin scene the cell is built from). The server (re)builds the cell and answers with
  ``facts`` (``FACT_KEYS``: which engine, its version, the GPU, what it built) and the cell's ``state``.
- ``reset``: ``arm`` (joint positions), ``ball`` (x, y, z, qw, qx, qy, qz), ``tray`` (x, y, z): the scene now, tick 0.
- ``step``: ``target`` (joint position targets) and ``tick`` (the tick this step makes). The server sets the targets
  and advances exactly one control tick of sim time. A tick that is not the next one is refused, so a lost or doubled
  step can never shift sim time.
- ``state``: the cell's state, nothing moves.
- ``bye``: the station is done; the arm keeps its pose.

State (``STATE_KEYS``): ``tick``, ``sim_time`` (s), ``joints``, ``ball`` (pose), ``ball_speed`` (m/s), ``tray``
(position), ``settled_s`` (sim seconds the ball has been in the tray at rest), ``fault`` (null, or why the physics
stopped: the server's sim watchdog), ``held`` (null, or why the arm is held).
"""
from __future__ import annotations

import ipaddress
import json
import math
import socket
import struct
import time
from typing import Any
from urllib.parse import urlsplit

WIRE_VERSION = 1
MAX_FRAME = 1 << 20  # bytes: a state is a few hundred
_LEN = struct.Struct(">I")
#: control rates a cell is built for (Hz): one step is 1 / control_hz of sim time, so a rate near zero is a step of
#: hours that wedges the physics in one call
CONTROL_HZ_RANGE = (1.0, 1000.0)
#: radians a state's joint may sit past its limit: MuJoCo's limits are soft and its arm overshoots by under 1e-3 in
#: the scripted runs; anything further is a cell the station cannot account for
STATE_LIMIT_TOL = 0.02
OPS = ("hello", "reset", "step", "state", "bye")
STATE_KEYS = ("tick", "sim_time", "joints", "ball", "ball_speed", "tray", "settled_s", "fault", "held")
FACT_KEYS = ("engine", "engine_version", "gpu", "asset_sha256", "scene_digest", "joints", "lo", "hi", "control_hz")
LOOPBACK_NAMES = ("localhost",)
TUNNEL_HINT = "reach a remote Isaac server through an ssh tunnel (ssh -N -L 8900:127.0.0.1:8900 <box>)"


class WireError(RuntimeError):
    """A frame or message that breaks the wire rules, or a link that failed. The message names why."""


def parse_address(address: Any) -> tuple[str, Any]:
    """``("tcp", (host, port))`` or ``("unix", path)``. Anything else is refused by name, never guessed at."""
    if not isinstance(address, str) or not address.strip():
        raise ValueError(f"the Isaac server address must be tcp://127.0.0.1:PORT or unix:///path, got {address!r}")
    u = urlsplit(address.strip())
    if u.scheme == "unix":
        if u.netloc or not u.path.startswith("/") or u.query or u.fragment:
            raise ValueError(f"address {address!r}: give unix:///absolute/path/to/socket")
        return "unix", u.path
    if u.scheme == "tcp":
        try:
            host, port = u.hostname, u.port
        except ValueError:
            raise ValueError(f"address {address!r}: the port must be a number from 1 to 65535") from None
        if not host or port is None or port < 1 or u.path not in ("", "/") or u.query or u.fragment or u.username:
            raise ValueError(f"address {address!r}: give tcp://127.0.0.1:PORT, nothing more")
        if host not in LOOPBACK_NAMES:
            try:
                loop = ipaddress.ip_address(host).is_loopback
            except ValueError:
                loop = False
            if not loop:
                raise ValueError(f"address {address!r}: only a loopback host is allowed; {TUNNEL_HINT}")
        return "tcp", (host, port)
    raise ValueError(f"address {address!r}: the scheme must be tcp or unix")


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not a number this wire carries")


def encode(msg: dict[str, Any]) -> bytes:
    """One frame. NaN or infinity anywhere is refused (``allow_nan=False``), never sent."""
    try:
        body = json.dumps(msg, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as e:
        raise WireError(f"cannot encode a {msg.get('op', 'reply')!r} message: {e}") from None
    if len(body) > MAX_FRAME:
        raise WireError(f"a message of {len(body)} bytes is over the {MAX_FRAME} byte frame limit")
    return _LEN.pack(len(body)) + body


def _recv_exact(sock: socket.socket, n: int, what: str, deadline: float | None) -> bytes:
    """``n`` bytes by ``deadline`` (``time.monotonic``). The deadline is the frame's, not each read's: a peer that
    trickles one byte at a time still runs out of time."""
    buf = bytearray()
    while len(buf) < n:
        try:
            if deadline is not None:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise socket.timeout
                sock.settimeout(left)
            chunk = sock.recv(n - len(buf))
        except socket.timeout:
            raise WireError(f"no whole {what} within the timeout"
                            f"{' (' + str(len(buf)) + ' of ' + str(n) + ' bytes came)' if buf else ''}") from None
        except OSError as e:
            raise WireError(f"the connection failed while reading the {what}: {e}") from None
        if not chunk:
            raise WireError(f"the connection closed while reading the {what}"
                            f"{' (after ' + str(len(buf)) + ' bytes)' if buf else ''}")
        buf += chunk
    return bytes(buf)


def read_frame(sock: socket.socket, what: str = "message") -> dict[str, Any]:
    """One message, checked: a JSON object of at most ``MAX_FRAME`` bytes with no NaN or infinity. The socket's
    timeout bounds the whole frame, header and body together, never one read at a time."""
    budget = sock.gettimeout()
    deadline = None if budget is None else time.monotonic() + budget
    try:
        (n,) = _LEN.unpack(_recv_exact(sock, _LEN.size, f"{what} header", deadline))
        if n == 0 or n > MAX_FRAME:
            raise WireError(f"a {what} frame of {n} bytes is outside 1 to {MAX_FRAME}")
        body = _recv_exact(sock, n, what, deadline)
    finally:
        try:
            sock.settimeout(budget)
        except OSError:
            pass  # closed meanwhile: the read already failed by name
    try:
        msg = json.loads(body.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeError, ValueError) as e:
        raise WireError(f"the {what} is not valid JSON: {e}") from None
    if not isinstance(msg, dict):
        raise WireError(f"the {what} must be a JSON object, got {type(msg).__name__}")
    return msg


def send_frame(sock: socket.socket, msg: dict[str, Any]) -> None:
    data = encode(msg)
    try:
        sock.sendall(data)
    except socket.timeout:
        raise WireError(f"sending {msg.get('op', 'a reply')!r} timed out") from None
    except OSError as e:
        raise WireError(f"the connection failed while sending {msg.get('op', 'a reply')!r}: {e}") from None


def connect(address: str, timeout_s: float) -> socket.socket:
    kind, where = parse_address(address)
    fam = socket.AF_UNIX if kind == "unix" else (socket.AF_INET6 if ":" in where[0] else socket.AF_INET)
    sock = socket.socket(fam, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    try:
        sock.connect(where)
    except OSError as e:
        sock.close()
        raise WireError(f"cannot reach the Isaac server at {address}: {e}") from None
    if kind == "tcp":
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # one small frame per tick: no Nagle wait
    return sock


# ---------------------------------------------------------------- message checks (both ends)

def number(v: Any, what: str) -> float:
    """A finite number, never a bool or text read as one."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise WireError(f"{what} must be a finite number, got {v!r}")
    return float(v)


def numbers(v: Any, n: int, what: str) -> list[float]:
    if not isinstance(v, list) or len(v) != n:
        raise WireError(f"{what} must be a list of {n} numbers, got {v!r}")
    return [number(x, f"{what}[{i}]") for i, x in enumerate(v)]


def whole(v: Any, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise WireError(f"{what} must be a whole number >= 0, got {v!r}")
    return v


def reason(v: Any, what: str) -> str | None:
    if v is None:
        return None
    if not isinstance(v, str) or not v.strip():
        raise WireError(f"{what} must be null or a sentence, got {v!r}")
    return v


def check_state(state: Any, dof: int, *, lo: Any = None, hi: Any = None,
                after: float | None = None) -> dict[str, Any]:
    """A state as the wire defines it, every field present and checked. Extra keys are refused: a field this side
    does not know is a version mismatch, not something to ignore. With ``lo`` and ``hi`` (the cell's limits from
    hello), a joint more than ``STATE_LIMIT_TOL`` past its limit is refused; with ``after`` (the sim time of the state
    before this one), a sim time that does not move forward is refused."""
    if not isinstance(state, dict):
        raise WireError(f"state must be an object, got {type(state).__name__}")
    keys = set(state)
    if keys != set(STATE_KEYS):
        missing, extra = sorted(set(STATE_KEYS) - keys), sorted(keys - set(STATE_KEYS))
        raise WireError(f"state fields differ from wire {WIRE_VERSION}: missing {missing}, unknown {extra}")
    out = {"tick": whole(state["tick"], "state.tick"), "sim_time": number(state["sim_time"], "state.sim_time"),
           "joints": numbers(state["joints"], dof, "state.joints"), "ball": numbers(state["ball"], 7, "state.ball"),
           "ball_speed": number(state["ball_speed"], "state.ball_speed"),
           "tray": numbers(state["tray"], 3, "state.tray"), "settled_s": number(state["settled_s"], "state.settled_s"),
           "fault": reason(state["fault"], "state.fault"), "held": reason(state["held"], "state.held")}
    if out["sim_time"] < 0 or out["ball_speed"] < 0 or out["settled_s"] < 0:
        raise WireError("state.sim_time, state.ball_speed and state.settled_s cannot be negative")
    if lo is not None and hi is not None:
        past = [f"joint {i} = {q} (limits [{a}, {b}])" for i, (q, a, b) in enumerate(zip(out["joints"], lo, hi))
                if not a - STATE_LIMIT_TOL <= q <= b + STATE_LIMIT_TOL]
        if past:
            raise WireError(f"state.joints are past the cell's limits by more than {STATE_LIMIT_TOL} rad: "
                            + "; ".join(past))
    if after is not None and not out["sim_time"] > after:
        raise WireError(f"state.sim_time {out['sim_time']} does not move forward from {after}")
    return out


def control_hz(v: Any, what: str = "control_hz") -> float:
    hz = number(v, what)
    lo, hi = CONTROL_HZ_RANGE
    if not lo <= hz <= hi:
        raise WireError(f"{what} must be {lo:g} to {hi:g} Hz, got {hz:g}")
    return hz


def check_facts(facts: Any) -> dict[str, Any]:
    if not isinstance(facts, dict) or set(facts) != set(FACT_KEYS):
        got = sorted(facts) if isinstance(facts, dict) else type(facts).__name__
        raise WireError(f"hello facts must hold exactly {list(FACT_KEYS)}, got {got}")
    for k in ("engine", "engine_version", "asset_sha256", "scene_digest"):
        if not isinstance(facts[k], str) or not facts[k].strip():
            raise WireError(f"hello facts.{k} must be a non-empty string, got {facts[k]!r}")
    if not isinstance(facts["gpu"], str):
        raise WireError(f"hello facts.gpu must be a string, got {facts['gpu']!r}")
    joints = facts["joints"]
    if not isinstance(joints, list) or not joints or not all(isinstance(j, str) and j for j in joints):
        raise WireError(f"hello facts.joints must be a non-empty list of names, got {joints!r}")
    n = len(joints)
    return {**facts, "lo": numbers(facts["lo"], n, "facts.lo"), "hi": numbers(facts["hi"], n, "facts.hi"),
            "control_hz": number(facts["control_hz"], "facts.control_hz")}
