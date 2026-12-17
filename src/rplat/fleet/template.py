"""Templates: one station definition, many stations made from it.

A ``Template`` holds what every station made from it must be: its devices (role, kind, adapter, joints, command
space, and for a simulated arm the pinned asset hashes), the safety profile its snapshot records, and its control
rate. Serials are not part of the match: each real station has its own devices.

A simulated station's wiring is rebuilt from the template (``wiring_for``): the arm's adapter and role, the camera
renderer and size from the camera bindings, and the safety settings read back from the profile. A template is only
made when that read back gives the same profile again, so a station enrolled from its template matches it.

``create_fleet`` makes ``n`` stations from a template across sites, enrolls each, checks each against the template,
and only then writes the ``fleet_created`` event that makes them a fleet. Ids are derived from the workspace,
template and names, and every record is written insert-only, so a create that stopped half way is finished by the
same create again and never doubles a station. Stations of a create that never finished are in no fleet.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rplat.schema import DeviceBinding, Event, Site, Station, StationSnapshot, Template, derived_id, is_id

__all__ = ["TemplateError", "FleetRefused", "FLEET_EVENT", "template_from_wiring", "save_template", "find_template",
           "wiring_for", "settings_of", "match", "station_names", "station_dir", "create_fleet", "fleet_stations",
           "FleetCreated"]

FLEET_EVENT = "fleet_created"
#: a template's camera binding carries how the simulated camera is rendered
CAMERA_PARAMS = ("renderer", "size")


class TemplateError(ValueError):
    """A template that cannot be made, found or wired, with the reason."""


class FleetRefused(ValueError):
    """A fleet that cannot be made or read, with every reason."""

    def __init__(self, reasons: Sequence[str]):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


def settings_of(profile: Mapping[str, Any]) -> dict[str, Any]:
    """The station config safety settings that give ``profile`` back (``rplat.station.limits.safety_profile``)."""
    from rplat.station.limits import SETTING_KEYS

    return {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in profile.items()
            if k in SETTING_KEYS and v is not None}


def _thaw(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {k: _thaw(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_thaw(x) for x in v]
    return v


def template_from_wiring(workspace_id: str, name: str, wiring: Any, allow_fakes: bool) -> Template:
    """The template of a simulated station config (``rplat.station.discovery.SimWiring``), read from the station it
    describes with nominal wiring. Refused (``TemplateError``) for a config whose wiring a template cannot carry."""
    from rplat.config import ConfigError
    from rplat.station.discovery import SIM_CAMERAS, SimStation, require_allowed
    from rplat.station.limits import ProfileError
    from rplat.station.limits import safety_profile as make_profile

    if not is_id(workspace_id, "ws"):
        raise TemplateError(f"workspace id must be a ws_ id, got {workspace_id!r}")
    if not isinstance(name, str) or not name.strip() or name != name.strip() or "/" in name:
        raise TemplateError(f"a template name is a plain non-empty name with no slash, got {name!r}")
    if dict(wiring.cameras) != {c: c for c in SIM_CAMERAS}:
        raise TemplateError("a template's cameras are the nominal ones: each camera plugged into its own place")
    if dict(wiring.policy or {}):
        raise TemplateError("a template cannot carry a policy runtime (policy:) yet: leave it out of the config")
    from rplat.slots.base import is_fake

    try:
        cls = require_allowed("robot", wiring.robot, allow_fakes)
    except ConfigError as e:
        raise TemplateError(str(e)) from None
    if not is_fake(cls):  # never built here: a real arm is not a simulated station
        raise TemplateError(f"robot {wiring.robot!r} is a real arm: a template is made from a simulated station config")
    try:
        with SimStation(wiring.nominal(), allow_fakes) as live:
            found, profile = live.found(), live.safety_profile()
            back = make_profile(live.robot.equipment(), {"safe_pose": tuple(live.robot.home_pose),
                                                         **settings_of(profile)})
    except (ConfigError, ProfileError) as e:
        raise TemplateError(str(e)) from None
    except Exception as e:  # noqa: BLE001 (a config the simulated station cannot be built from is refused by name)
        raise TemplateError(f"a template cannot hold this station config (robot {wiring.robot!r}, renderer "
                            f"{wiring.renderer!r}, role {wiring.role!r}): {type(e).__name__}: "
                            f"{' '.join(str(e).split())}") from None
    if back != profile:
        raise TemplateError("the safety settings do not read back from their profile: no template is made, since a "
                            "station built from it would not match it")
    devices = []
    for f in sorted(found, key=lambda f: f.role):
        if f.kind == "camera":
            params: dict[str, Any] = {"renderer": wiring.renderer, "size": list(wiring.size)}
        elif f.assets:
            params = {"asset_pins": dict(f.assets)}
        else:
            params = {}
        devices.append(DeviceBinding(role=f.role, kind=f.kind, adapter=f.adapter, serial=f.serial, params=params,
                                     joint_names=f.joint_names, command_space=f.command_space))
    return Template(id=derived_id("tpl", workspace_id, name), workspace_id=workspace_id, name=name,
                    devices=tuple(devices), safety_profile=profile, control_hz=float(wiring.control_hz))


def _content(t: Template) -> dict[str, Any]:
    return t.model_dump(mode="json", exclude={"created_at"})


def _insert(meta: Any, record: Any) -> Any:
    """Write ``record`` only if no record has its id; an equal one (all but its time) is the same write again and
    is returned as stored. Anything else stored under the id is refused."""
    from rplat.store.integrity import StaleVersion
    from rplat.store.scope import WorkspaceMismatch

    cls = type(record)
    if record.workspace_id != getattr(meta, "workspace_id", record.workspace_id):
        raise WorkspaceMismatch(f"{cls.record_kind()} {record.id} is in workspace {record.workspace_id}, this store "
                                f"is scoped to {meta.workspace_id}")
    raw = getattr(meta, "store", meta)  # a scoped store: its workspace is checked above
    for _ in range(2):
        old = meta.try_get(cls, record.id)
        if old is not None:
            if old.model_dump(mode="json", exclude={"created_at"}) != record.model_dump(mode="json",
                                                                                          exclude={"created_at"}):
                raise FleetRefused([f"{cls.record_kind()} {record.id} is already stored with other content"])
            return old
        try:
            return raw.put_if_unmoved(record, {(cls.record_kind(), record.id): None})
        except (StaleVersion, ValueError):
            continue  # another writer stored it first: read what it wrote
    raise FleetRefused([f"{cls.record_kind()} {record.id}: could not be written"])


def save_template(meta: Any, template: Template, lock: Any = None) -> tuple[Template, bool]:
    """Store ``template`` under its name. The same template again is a no-op; another template under a name already
    used in the workspace is refused. Returns the stored template and whether it was new."""
    import contextlib

    with lock if lock is not None else contextlib.nullcontext():
        same = [t for t in meta.find(Template, name=template.name) if t.workspace_id == template.workspace_id]
        for t in same:
            if t.id != template.id or _content(t) != _content(template):
                raise TemplateError(f"template {template.name!r} already exists ({t.id}) with other content: "
                                    "pick another name")
        if same:
            return same[0], False
        try:
            return _insert(meta, template), True
        except FleetRefused as e:
            raise TemplateError(str(e)) from None


def find_template(meta: Any, workspace_id: str, ref: str) -> Template:
    """The template named ``ref``, or with id ``ref``, in this workspace. Unknown or ambiguous is refused."""
    if is_id(ref, "tpl"):
        t = meta.try_get(Template, ref)
        if t is None or t.workspace_id != workspace_id:
            raise TemplateError(f"no template {ref} in workspace {workspace_id}")
        return t
    found = [t for t in meta.find(Template, name=ref) if t.workspace_id == workspace_id]
    if not found:
        raise TemplateError(f"no template named {ref!r} in workspace {workspace_id}: make one with "
                            f"`rplat fleet template {ref}`")
    if len(found) > 1:
        raise TemplateError(f"{len(found)} templates are named {ref!r}: give its id ({', '.join(t.id for t in found)})")
    return found[0]


def wiring_for(template: Template, station: str) -> Any:
    """The simulated wiring of station ``station`` made from ``template``. A template it cannot be read from (not
    one arm, cameras without a renderer and size, a profile with no settings) is refused, never guessed."""
    from rplat.station.discovery import SimWiring

    arms = [d for d in template.devices if d.kind == "arm"]
    if len(arms) != 1:
        raise TemplateError(f"template {template.name!r}: a simulated station has one arm, the template has "
                            f"{len(arms)}")
    cams = [d for d in template.devices if d.kind == "camera"]
    if not cams:
        raise TemplateError(f"template {template.name!r} has no cameras")
    looks = set()
    for c in cams:
        missing = [k for k in CAMERA_PARAMS if k not in c.params]
        if missing:
            raise TemplateError(f"template {template.name!r}: camera {c.role} does not say its {', '.join(missing)}")
        looks.add((c.params["renderer"], tuple(c.params["size"])))
    if len(looks) != 1:
        raise TemplateError(f"template {template.name!r}: its cameras do not share one renderer and size")
    (renderer, size), = looks
    if not template.safety_profile:
        raise TemplateError(f"template {template.name!r} has no safety profile")
    arm = arms[0]
    return SimWiring(station=station, role=arm.role, renderer=str(renderer), size=(int(size[0]), int(size[1])),
                     control_hz=float(template.control_hz), safety=settings_of(_thaw(template.safety_profile)),
                     robot=arm.adapter)


def match(template: Template, snapshot: StationSnapshot | None) -> list[str]:
    """How a station's snapshot differs from its template; empty when it matches. No snapshot never matches."""
    if snapshot is None:
        return ["no snapshot: the station was never enrolled"]
    out: list[str] = []
    if float(snapshot.control_hz) != float(template.control_hz):
        out.append(f"control rate {snapshot.control_hz:g} Hz, the template's is {template.control_hz:g} Hz")
    if _thaw(snapshot.safety_profile) != _thaw(template.safety_profile):
        keys = sorted(k for k in set(snapshot.safety_profile) | set(template.safety_profile)
                      if _thaw(snapshot.safety_profile.get(k)) != _thaw(template.safety_profile.get(k)))
        out.append(f"safety profile differs from the template's: {', '.join(keys)}")
    want = {d.role: d for d in template.devices}
    have = {d.role: d for d in snapshot.devices}
    for role in sorted(set(want) - set(have)):
        out.append(f"{role}: in the template, missing from the station")
    for role in sorted(set(have) - set(want)):
        out.append(f"{role}: on the station, not in the template")
    for role in sorted(set(want) & set(have)):
        a, b = want[role], have[role]
        for what in ("kind", "adapter", "joint_names", "command_space"):
            if getattr(a, what) != getattr(b, what):
                out.append(f"{role}: {what} {getattr(b, what)!r}, the template's is {getattr(a, what)!r}")
        pins = a.params.get("asset_pins")
        if pins is not None and _thaw(b.params.get("asset_pins")) != _thaw(pins):
            out.append(f"{role}: built from other asset files than the template's")
    return out


def station_names(prefix: str, n: int) -> list[str]:
    width = max(2, len(str(n)))
    return [f"{prefix}-{i:0{width}d}" for i in range(1, n + 1)]


@dataclass
class FleetCreated:
    template: Template
    sites: list[Site]
    stations: list[Station]
    event: Event
    made: list[str] = field(default_factory=list)  # names of the stations this call made (the rest already were)

    def to_dict(self) -> dict[str, Any]:
        site = {s.id: s.name for s in self.sites}
        return {"template": self.template.name, "template_id": self.template.id, "event_id": self.event.id,
                "sites": [{"site": s.name, "site_id": s.id} for s in self.sites],
                "stations": [{"station": s.name, "station_id": s.id, "site": site.get(s.site_id),
                              "snapshot_id": s.current_snapshot_id} for s in self.stations],
                "made": list(self.made)}


def create_fleet(platform: Any, *, workspace_id: str, template: Template, n: int, sites: Sequence[str],
                 prefix: str | None = None, allow_fakes: bool = False) -> FleetCreated:
    """Make ``n`` stations from ``template`` spread over the named ``sites`` (in blocks, as even as can be: ten over
    two is five and five), enroll each, check each matches the template, then record the fleet. Every refusal comes
    before anything is written, except one that only enrollment can find; that leaves stations in no fleet, which
    the same create finishes."""
    from rplat.data.index import Index
    from rplat.fleet import site as _site
    from rplat.store.scope import scoped

    meta = scoped(platform.meta, workspace_id)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise FleetRefused([f"the number of stations is a whole number >= 1, got {n!r}"])
    names = list(sites)
    reasons = []
    if not names:
        reasons.append("a fleet needs at least one site")
    if len(names) > n:
        reasons.append(f"{len(names)} sites for {n} stations: every site needs a station")
    if len(set(names)) != len(names):
        reasons.append("a site is named twice")
    reasons += [f"site name {s!r} is blank" for s in names if not isinstance(s, str) or not s.strip()]
    if template.workspace_id != workspace_id:
        reasons.append(f"template {template.id} is not in workspace {workspace_id}")
    prefix = template.name if prefix is None else prefix
    if not isinstance(prefix, str) or not prefix.strip() or "/" in prefix:
        reasons.append(f"station name prefix {prefix!r} is blank or has a slash")
    if reasons:
        raise FleetRefused(reasons)
    try:
        wirings = {nm: wiring_for(template, nm) for nm in station_names(prefix, n)}
        from rplat.station.discovery import require_allowed

        require_allowed("robot", next(iter(wirings.values())).robot, allow_fakes)
    except (TemplateError, ValueError) as e:
        raise FleetRefused([str(e)]) from None
    blocks = _site.assign(n, len(names))
    with Index(platform.home / "index").locked():
        site_of = _site.site_ids(meta, workspace_id, names)  # nothing is written until every check has passed
        planned = []
        clash = []
        for i, nm in enumerate(wirings):
            want = Station(id=derived_id("sta", workspace_id, template.id, nm), workspace_id=workspace_id, name=nm,
                           site_id=site_of[blocks[i]], template_id=template.id)
            for s in meta.find(Station, name=nm):
                if s.id != want.id:
                    clash.append(f"station {nm!r} already exists ({s.id}) and was not made from this template")
            held = meta.try_get(Station, want.id)  # what holds this fleet station's id, by any name
            if held is not None:
                if held.name != nm:
                    clash.append(f"station {want.id} of {nm!r} is stored under the name {held.name!r}")
                elif held.template_id != template.id:
                    clash.append(f"station {nm!r} ({want.id}) is no longer from template {template.name}")
                elif held.site_id != want.site_id:
                    clash.append(f"station {nm!r} already exists at another site ({held.site_id})")
            planned.append(want)
        if clash:
            raise FleetRefused(clash)
        site_recs = _site.ensure_sites(meta, workspace_id, names)
        made, stations = [], []
        for want in planned:
            old = meta.try_get(Station, want.id)
            if old is None:
                old = _insert(meta, want)
                made.append(want.name)
            stations.append(old)
        # enrolled under the lock too: a second create of the same fleet waits, then finds them enrolled
        stations = [_enroll(platform, meta, s, wirings[s.name], allow_fakes) for s in stations]
        # the check and the record under one lock; a later change of a snapshot is for `fleet run` to catch
        problems = [f"{s.name}: {d}" for s in stations
                    for d in match(template, meta.try_get(StationSnapshot, s.current_snapshot_id))]
        if problems:
            raise FleetRefused(problems)
        ids = [s.id for s in stations]
        ev = Event(id=derived_id("ev", workspace_id, template.id, FLEET_EVENT, *ids), workspace_id=workspace_id,
                   type=FLEET_EVENT, data={"template_id": template.id, "station_ids": ids,
                                           "site_ids": [s.id for s in site_recs], "names": [s.name for s in stations]})
        ev = _insert(meta, ev)
    return FleetCreated(template, site_recs, stations, ev, made)


def station_dir(platform: Any, workspace_id: str, station_id: str) -> Any:
    """A fleet station's folder (its calibration file and sim calibration device), keyed by workspace and station
    id, so a station of the same name in another workspace never shares it. Every fleet run uses the same."""
    if not is_id(workspace_id, "ws") or not is_id(station_id, "sta"):
        raise TemplateError(f"a fleet station folder needs a ws_ and a sta_ id, got {workspace_id!r}, {station_id!r}")
    return platform.workdir("fleet-stations", workspace_id, station_id)


def _enroll(platform: Any, meta: Any, station: Station, wiring: Any, allow_fakes: bool) -> Station:
    """Enroll a simulated station with its nominal wiring, the way its first run would. Already enrolled: as is."""
    from rplat.station import calibration as cal
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation

    if snap.current_snapshot(meta, station) is not None:
        return meta.get(Station, station.id)
    folder = station_dir(platform, station.workspace_id, station.id)
    files = cal.CalibrationFile(folder / "calibration", station.id, station.workspace_id)
    device = cal.SimCalibrationDevice(folder / "device")
    with SimStation(wiring.nominal(), allow_fakes) as live:
        snap.enroll(platform.meta, platform.blob, station, live.found(), live.sensors, files, device,
                    wiring.control_hz, safety_profile=live.safety_profile())
    return meta.get(Station, station.id)


def fleet_stations(meta: Any, workspace_id: str, template: Template) -> list[Station]:
    """The stations of ``template``'s fleet in this workspace, by name: every station a ``fleet_created`` event
    names. A station an event names that is gone, moved to another template or another workspace is refused."""
    from rplat.store.scope import scoped

    meta = scoped(meta, workspace_id)
    ids: dict[str, None] = {}
    for e in meta.find(Event, type=FLEET_EVENT):
        if e.data.get("template_id") == template.id:
            ids.update(dict.fromkeys(e.data.get("station_ids") or ()))
    out, bad = [], []
    for sid in ids:
        s = meta.try_get(Station, sid)
        if s is None:
            bad.append(f"station {sid} of the fleet is not in workspace {workspace_id}")
        elif s.template_id != template.id:
            bad.append(f"station {s.name} ({sid}) is no longer from template {template.name}")
        else:
            out.append(s)
    if bad:
        raise FleetRefused(bad)
    return sorted(out, key=lambda s: s.name)
