"""Find a station's devices and bind them by unique id.

A device is bound by its hardware serial, never by an OS index (``/dev/video0`` moves when a cable is replugged).
``discover`` lists what is actually plugged in and what role each device reports; ``check_identity`` compares that
with the bindings a station was enrolled with and names every disagreement. Two cameras that traded places are one
finding that names both roles.

Fakes are refused unless ``allow_fakes`` is true. ``robot`` is not a slot that config chooses, so the station layer
applies the same rule as ``Config.check`` itself (``require_allowed``).

Which arm and where its policy runs are station config, not code (B01): ``robot`` names the robot adapter (any arm
of the simulated ball into tray cell: ``sim6``, ``sim7``), and ``policy`` says where the station's policy runs
(empty: in this process; ``{adapter: http, ...}``: behind a policy server, see ``rplat.adapters.policy.http``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import yaml

from rplat import yamlfile
from rplat.config import ConfigError

SIM_CAMERAS = ("overhead", "front", "wrist")
WIRING_KEYS = frozenset({"station", "role", "cameras", "renderer", "size", "control_hz", "safety", "robot", "policy"})


@dataclass(frozen=True)
class Found:
    """A device as discovered: the role it reports and its unique hardware id."""

    role: str
    kind: str
    serial: str
    adapter: str
    joint_names: tuple[str, ...] = ()
    command_space: str | None = None
    shape: tuple[int, ...] = ()
    rate_hz: float | None = None
    assets: tuple[tuple[str, str], ...] = ()  # (asset file, pinned sha256) the device was built from


@dataclass(frozen=True)
class Finding:
    """One named reason a check blocks."""

    check: str  # identity, reference_image, stream_health, calibration, enrollment
    roles: tuple[str, ...]
    detail: str

    def line(self) -> str:
        return f"{self.check}: {self.detail}"


def require_allowed(slot: str, name: str, allow_fakes: bool) -> type:
    """The adapter class, refused when it is a fake and fakes are not allowed (a real ``True``, as in Config)."""
    from rplat import slots
    from rplat.slots.base import is_fake

    found = slots.adapters(slot)
    if name not in found:
        raise ConfigError(f"{slot}: no adapter {name!r}; known: {sorted(found)}")
    cls = found[name]
    if is_fake(cls) and allow_fakes is not True:
        raise ConfigError(f"{slot}: {name!r} is a fake (tests only); set allow_fakes to use it")
    return cls


@dataclass(frozen=True)
class SimWiring:
    """How a simulated station is wired. ``cameras`` maps a camera role to the sim camera behind it (default each
    its own); swap two entries to model two cameras plugged into each other's place."""

    station: str = "sim6"
    role: str = "follower"
    cameras: Mapping[str, str] = field(default_factory=lambda: {c: c for c in SIM_CAMERAS})
    renderer: str = "flat"
    size: tuple[int, int] = (120, 160)  # rows, columns
    control_hz: float = 30.0
    safety: Mapping[str, Any] = field(default_factory=dict)  # safety settings (``rplat.station.limits``)
    robot: str = "sim6"  # the robot adapter: an arm of the simulated ball into tray cell
    policy: Mapping[str, Any] = field(default_factory=dict)  # where the policy runs; empty: in this process

    def nominal(self) -> "SimWiring":
        return SimWiring(self.station, self.role, {c: c for c in SIM_CAMERAS}, self.renderer, self.size, self.control_hz,
                         dict(self.safety), self.robot, dict(self.policy))


def load_wiring(path: str | Path | None, text: str | None = None) -> SimWiring:
    """Read a station config (YAML). No path: the nominal sim6 wiring. Unknown keys and bad values are refused.
    ``text``: the config already read from ``path`` (so a caller hashes exactly the bytes that were parsed)."""
    if path is None:
        return SimWiring()
    try:
        d = yamlfile.load(Path(path).read_text(encoding="utf-8") if text is None else text)
    except (OSError, UnicodeError, yaml.YAMLError) as e:
        raise ConfigError(f"{path}: cannot read the station config: {' '.join(str(e).split())}") from None
    d = {} if d is None else d
    if not isinstance(d, dict):
        raise ConfigError(f"{path}: must be a mapping, got {type(d).__name__}")
    unknown = set(map(str, d)) - WIRING_KEYS
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}; known: {sorted(WIRING_KEYS)}")
    base = SimWiring()
    cams = d.get("cameras", dict(base.cameras))
    if (not isinstance(cams, dict) or set(map(str, cams)) != set(SIM_CAMERAS)
            or not set(map(str, cams.values())) <= set(SIM_CAMERAS)):
        raise ConfigError(f"{path}: cameras maps each of {list(SIM_CAMERAS)} to a sim camera in {list(SIM_CAMERAS)}")
    size = d.get("size", list(base.size))
    if not (isinstance(size, (list, tuple)) and len(size) == 2
            and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in size)):
        raise ConfigError(f"{path}: size is [rows, columns], whole numbers > 0")
    hz = d.get("control_hz", base.control_hz)
    if isinstance(hz, bool) or not isinstance(hz, (int, float)) or hz <= 0:
        raise ConfigError(f"{path}: control_hz must be a number > 0")
    from rplat.station.limits import ProfileError, check_settings

    safety = d.get("safety") or {}
    if not isinstance(safety, dict):
        raise ConfigError(f"{path}: safety must be a mapping of safety settings")
    try:
        safety = check_settings(safety, f"{path}: safety")
    except ProfileError as e:
        raise ConfigError(str(e)) from None
    robot = d.get("robot", base.robot)
    if not isinstance(robot, str) or not robot:
        raise ConfigError(f"{path}: robot must name a robot adapter, got {robot!r}")
    policy = check_policy_runtime(d.get("policy", {}), f"{path}: policy")
    return SimWiring(str(d.get("station", base.station)), str(d.get("role", base.role)),
                     {str(k): str(v) for k, v in cams.items()}, str(d.get("renderer", base.renderer)),
                     (size[0], size[1]), float(hz), safety, robot, policy)


def check_policy_runtime(d: Any, what: str = "policy") -> dict[str, Any]:
    """A station's policy runtime config, checked: empty (in this process) or ``{adapter: <policy adapter>, ...}``
    where the adapter can host a station's policy (``host``) and accepts the rest (``check_host_config``). Anything
    else is refused by name, never run in process instead."""
    from rplat import slots

    if d is None or d == {}:
        return {}
    if not isinstance(d, dict):
        raise ConfigError(f"{what} must be a mapping such as {{adapter: http, url: ...}}, got {type(d).__name__}")
    name = d.get("adapter")
    found = slots.adapters("policy")
    if not isinstance(name, str) or name not in found:
        raise ConfigError(f"{what}: adapter must name a policy adapter, got {name!r}; known: {sorted(found)}")
    cls = found[name]
    if getattr(cls, "host", None) is None or getattr(cls, "check_host_config", None) is None:
        raise ConfigError(f"{what}: policy adapter {name!r} cannot run a station's policy for it (it has no host)")
    try:
        rest = cls.check_host_config({str(k): v for k, v in d.items() if k != "adapter"})
    except ValueError as e:
        raise ConfigError(f"{what}: {e}") from None
    return {"adapter": name, **rest}


class SimStation:
    """The live devices of a simulated station: the configured arm of the ball into tray cell (``wiring.robot``)
    and its three cameras. Open it, read, close it.

    ``camera_worker``: draw the cameras in a worker process on their own clock, so the control loop's tick never
    draws them (``rplat.adapters.sensors.sim``, CHI-1155). A session on real time sets it (``rplat run``, ``rplat
    collect``, takeover and escalation runs: ``clock.real``). A session on sim time leaves it off, as does everything
    else (checks, enrolment, tests): there each read draws the cell as it is, the same every run."""

    def __init__(self, wiring: SimWiring, allow_fakes: bool, clock: Callable[[], float] = time.monotonic,
                 camera_worker: bool = False):
        from rplat import slots

        require_allowed("robot", wiring.robot, allow_fakes)
        self.wiring = wiring
        self.robot = slots.create("robot", wiring.robot, role=wiring.role, control_hz=wiring.control_hz, clock=clock)
        if getattr(self.robot, "home_pose", None) is None:
            raise ConfigError(f"robot {wiring.robot!r} is not an arm of the simulated cell (it states no home pose)")
        self.sensors = slots.create("sensors", "sim", robot=self.robot, renderer=wiring.renderer, size=wiring.size,
                                    cameras=dict(wiring.cameras), rate_hz=wiring.control_hz, clock=clock,
                                    worker=camera_worker)

    def open(self) -> "SimStation":
        """Connect the arm, then open the cameras. One that fails (Ctrl-C included, a connect that failed part way
        too) leaves nothing open: the arm is disconnected, and a disconnect that fails is a note on the error."""
        try:
            self.robot.connect()  # a simulation: nothing real moves
            self.sensors.open()
        except BaseException as e:
            try:
                self.robot.disconnect()
            except BaseException as d:  # noqa: BLE001 - the open's error is the one raised; this one is said
                e.add_note(f"disconnecting the arm failed: {type(d).__name__}: {d}")
            raise
        return self

    def close(self) -> None:
        """Close the cameras, then disconnect the arm, whatever the cameras' close raised. The first failure is
        raised; a second one is a note on it, never in its place."""
        first: BaseException | None = None
        try:
            self.sensors.close()
        except BaseException as e:  # noqa: BLE001 - raised below, after the arm's disconnect
            first = e
        try:
            self.robot.disconnect()
        except BaseException as e:
            if first is None:
                raise
            first.add_note(f"disconnecting the arm failed too: {type(e).__name__}: {e}")
        if first is not None:
            raise first

    def __enter__(self) -> "SimStation":
        return self.open()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def found(self) -> tuple[Found, ...]:
        return discover(self.robot, self.sensors)

    def safety_profile(self) -> dict[str, Any]:
        """The station's safety profile for its snapshot: the arm rests and starts at its own home pose unless the
        config says otherwise. A setting that does not fit the arm raises ``ConfigError``."""
        from rplat.station.limits import ProfileError, safety_profile

        try:
            return safety_profile(self.robot.equipment(), {"safe_pose": tuple(self.robot.home_pose),
                                                            **self.wiring.safety})
        except ProfileError as e:
            raise ConfigError(str(e)) from None


def discover(robot: Any, sensors: Any) -> tuple[Found, ...]:
    """What is plugged in: each arm the robot drives and each camera the sensors read, by serial."""
    out: list[Found] = []
    for d in robot.devices():
        pins = d.get("asset_pins") or {}  # the pinned files a simulated arm states it is built from
        out.append(Found(role=d["role"], kind=d["kind"], serial=d["serial"], adapter=d.get("adapter", ""),
                         joint_names=tuple(d.get("joint_names", ())), command_space=d.get("command_space"),
                         assets=tuple(sorted(pins.items()))))
    for m in sensors.modalities():
        if m.kind == "image":
            out.append(Found(role=m.role, kind="camera", serial=m.serial, adapter="sim", shape=tuple(m.shape),
                             rate_hz=m.rate_hz))
    return tuple(out)


def check_identity(expected: Iterable[Any], found: Iterable[Found]) -> list[Finding]:
    """Compare the enrolled bindings (``DeviceBinding``) with what is found. Every disagreement is named.

    A swap (role A reports B's serial and role B reports A's) is one finding that names both roles."""
    expected = list(expected)
    found = list(found)
    by_role = {f.role: f for f in found}
    holder = {f.serial: f.role for f in found}  # serial -> the role it reports as
    want = {b.role: b.serial for b in expected}
    findings: list[Finding] = []
    handled: set[str] = set()
    roles_by_serial: dict[str, list[str]] = {}
    for f in found:
        roles_by_serial.setdefault(f.serial, []).append(f.role)
    for serial, roles in sorted(roles_by_serial.items()):
        if len(roles) > 1:
            findings.append(Finding("identity", tuple(sorted(roles)),
                                    f"{' and '.join(sorted(roles))} share serial {serial}: a serial is one device"))
    dup_roles = {r for f in findings for r in f.roles}
    for b in expected:
        if b.role in dup_roles:
            handled.add(b.role)
        if b.role in handled:
            continue
        got = by_role.get(b.role)
        if got is not None and got.serial == b.serial:
            continue
        other = holder.get(b.serial)  # the role now reporting this role's serial
        if got is not None and other in want and other != b.role and by_role[other].serial == want[b.role] \
                and got.serial == want[other]:
            handled.update((b.role, other))
            findings.append(Finding("identity", tuple(sorted((b.role, other))),
                                    f"{b.role} and {other} are swapped: serial {b.serial} reports as {other}, "
                                    f"serial {got.serial} reports as {b.role}"))
            continue
        handled.add(b.role)
        if got is None:
            where = f"; serial {b.serial} reports as {other}" if other else ""
            findings.append(Finding("identity", tuple(r for r in (b.role, other) if r),
                                    f"{b.role} is missing: no device reports it{where}"))
        else:
            where = f" (serial {b.serial} reports as {other})" if other else ""
            findings.append(Finding("identity", tuple(r for r in (b.role, other) if r),
                                    f"{b.role} is bound to serial {b.serial} but the device reporting that role "
                                    f"has serial {got.serial}{where}"))
    return findings
