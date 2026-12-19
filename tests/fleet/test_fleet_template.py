"""Templates and fleets: stations made from one template match it, sites group them, workspaces stay apart."""
import threading

import pytest

from rplat.config import Config
from rplat.fleet import site as fsite
from rplat.fleet.template import (FLEET_EVENT, FleetRefused, TemplateError, create_fleet, find_template,
                                  fleet_stations, match, save_template, template_from_wiring, wiring_for)
from rplat.platform import Platform
from rplat.schema import Event, Site, Station, StationSnapshot, Template, new_id
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.store.scope import scoped

WS = snap.LOCAL_WORKSPACE_ID


def platform(home):
    home.mkdir(parents=True, exist_ok=True)
    return Platform(Config(home=home, allow_fakes=True))


def make_template(p, name="t", ws=WS, **wiring):
    t = template_from_wiring(ws, name, SimWiring(**wiring), allow_fakes=True)
    return save_template(p.meta, t)[0]


def test_a_template_holds_the_devices_profile_and_rate_of_its_config(home):
    p = platform(home)
    t = make_template(p, control_hz=50.0, safety={"max_speed": 1.5}, renderer="flat", size=(60, 80))
    assert t.control_hz == 50.0 and set(t.safety_profile["max_speed"]) == {1.5}
    kinds = {d.role: (d.kind, d.adapter) for d in t.devices}
    assert kinds == {"follower": ("arm", "sim6"), "cam_front": ("camera", "sim"), "cam_overhead": ("camera", "sim"),
                     "cam_wrist": ("camera", "sim")}
    arm = next(d for d in t.devices if d.kind == "arm")
    assert dict(arm.params["asset_pins"])  # the arm is pinned to its asset files
    w = wiring_for(t, "x-01")
    assert (w.station, w.robot, w.role, w.renderer, w.size, w.control_hz) == ("x-01", "sim6", "follower", "flat",
                                                                               (60, 80), 50.0)


def test_a_template_refuses_what_it_cannot_carry(home):
    with pytest.raises(TemplateError, match="nominal"):
        template_from_wiring(WS, "t", SimWiring(cameras={"overhead": "front", "front": "overhead", "wrist": "wrist"}),
                             allow_fakes=True)
    with pytest.raises(TemplateError, match="policy runtime"):
        template_from_wiring(WS, "t", SimWiring(policy={"adapter": "fake_remote"}), allow_fakes=True)
    with pytest.raises(TemplateError, match="fake"):
        template_from_wiring(WS, "t", SimWiring(), allow_fakes=False)
    for bad in ("", " t", "a/b"):
        with pytest.raises(TemplateError, match="plain non-empty name"):
            template_from_wiring(WS, bad, SimWiring(), allow_fakes=True)
    with pytest.raises(TemplateError, match="ws_"):
        template_from_wiring("nope", "t", SimWiring(), allow_fakes=True)


def test_one_name_one_template(home):
    p = platform(home)
    t = make_template(p)
    again, new = save_template(p.meta, template_from_wiring(WS, "t", SimWiring(), allow_fakes=True))
    assert again.id == t.id and new is False
    with pytest.raises(TemplateError, match="other content"):
        save_template(p.meta, template_from_wiring(WS, "t", SimWiring(control_hz=50.0), allow_fakes=True))
    assert find_template(p.meta, WS, "t").id == t.id == find_template(p.meta, WS, t.id).id
    with pytest.raises(TemplateError, match="no template named"):
        find_template(p.meta, WS, "u")


def test_a_template_wiring_is_never_guessed(home):
    p = platform(home)
    t = make_template(p)
    cams = [d for d in t.devices if d.kind == "camera"]
    no_size = Template(workspace_id=WS, name="u", devices=tuple(
        d.model_copy(update={"params": {"renderer": "flat"}}) if d is cams[0] else d for d in t.devices),
        safety_profile=dict(t.safety_profile))
    with pytest.raises(TemplateError, match="size"):
        wiring_for(no_size, "s")
    no_arm = Template(workspace_id=WS, name="v", devices=tuple(cams), safety_profile=dict(t.safety_profile))
    with pytest.raises(TemplateError, match="one arm"):
        wiring_for(no_arm, "s")
    no_profile = Template(workspace_id=WS, name="w", devices=t.devices)
    with pytest.raises(TemplateError, match="no safety profile"):
        wiring_for(no_profile, "s")


def test_ten_stations_match_the_template_over_two_sites(home):
    p = platform(home)
    t = make_template(p)
    done = create_fleet(p, workspace_id=WS, template=t, n=10, sites=["site-1", "site-2"], allow_fakes=True)
    assert [s.name for s in done.stations] == [f"t-{i:02d}" for i in range(1, 11)]
    assert len(done.made) == 10
    by = fsite.by_site(done.stations, done.sites)
    assert [len(by[s.id]) for s in done.sites] == [5, 5]
    for s in done.stations:
        assert s.template_id == t.id
        assert match(t, p.meta.get(StationSnapshot, s.current_snapshot_id)) == []
    assert [s.id for s in fleet_stations(p.meta, WS, t)] == [s.id for s in done.stations]
    ev = p.meta.get(Event, done.event.id)
    assert ev.type == FLEET_EVENT and list(ev.data["station_ids"]) == [s.id for s in done.stations]


def test_a_second_create_of_the_same_fleet_changes_nothing(home):
    p = platform(home)
    t = make_template(p)
    a = create_fleet(p, workspace_id=WS, template=t, n=3, sites=["s1"], allow_fakes=True)
    b = create_fleet(p, workspace_id=WS, template=t, n=3, sites=["s1"], allow_fakes=True)
    assert b.made == [] and [s.id for s in a.stations] == [s.id for s in b.stations] and a.event.id == b.event.id
    assert len(p.meta.find(Station)) == 3 and len(p.meta.find(Site)) == 1


def test_a_station_name_in_use_is_refused_before_anything_is_written(home):
    p = platform(home)
    t = make_template(p)
    snap.ensure_station(p.meta, "t-02", WS)  # made by `rplat run`, not from the template
    with pytest.raises(FleetRefused, match="t-02.*not made from this template"):
        create_fleet(p, workspace_id=WS, template=t, n=3, sites=["s1"], allow_fakes=True)
    assert [s.name for s in p.meta.find(Station)] == ["t-02"]
    assert p.meta.find(Site) == []  # the refusal wrote no site either
    create_fleet(p, workspace_id=WS, template=t, n=2, sites=["s1"], prefix="u", allow_fakes=True)
    with pytest.raises(FleetRefused, match="another site"):
        create_fleet(p, workspace_id=WS, template=t, n=2, sites=["s2"], prefix="u", allow_fakes=True)


@pytest.mark.parametrize("n,sites,words", [(0, ["a"], "whole number"), (2, [], "at least one site"),
                                           (1, ["a", "b"], "every site needs a station"),
                                           (2, ["a", "a"], "named twice"), (2, [" "], "blank")])
def test_bad_fleet_shapes_are_refused(home, n, sites, words):
    p = platform(home)
    t = make_template(p)
    with pytest.raises(FleetRefused, match=words):
        create_fleet(p, workspace_id=WS, template=t, n=n, sites=sites, allow_fakes=True)
    assert p.meta.find(Station) == []


def test_a_create_that_stops_half_way_makes_no_fleet_and_the_same_create_finishes_it(home, monkeypatch):
    from rplat.fleet import template as tpl

    p = platform(home)
    t = make_template(p)
    real, calls = tpl._enroll, []

    def dies_on_the_third(*a, **kw):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*a, **kw)

    monkeypatch.setattr(tpl, "_enroll", dies_on_the_third)
    with pytest.raises(KeyboardInterrupt):
        create_fleet(p, workspace_id=WS, template=t, n=4, sites=["s1"], allow_fakes=True)
    assert fleet_stations(p.meta, WS, t) == []  # stations exist, but no fleet names them
    assert p.meta.find(Event, type=FLEET_EVENT) == []
    monkeypatch.setattr(tpl, "_enroll", real)
    done = create_fleet(p, workspace_id=WS, template=t, n=4, sites=["s1"], allow_fakes=True)
    assert done.made == [] and len(fleet_stations(p.meta, WS, t)) == 4 and len(p.meta.find(Station)) == 4


def test_a_station_that_does_not_match_after_enrolling_keeps_the_fleet_unmade(home, monkeypatch):
    from rplat.fleet import template as tpl

    p = platform(home)
    t = make_template(p)
    monkeypatch.setattr(tpl, "match", lambda t, s: ["control rate 50 Hz, the template's is 30 Hz"])
    with pytest.raises(FleetRefused, match="t-01: control rate"):
        create_fleet(p, workspace_id=WS, template=t, n=2, sites=["s1"], allow_fakes=True)
    assert p.meta.find(Event, type=FLEET_EVENT) == []


def test_two_creates_with_clashing_names_never_both_make_them(home, monkeypatch):
    """Create A holds the lock between its name check and its writes; create B, from another template with the same
    station names, waits for it, then sees A's stations and is refused."""
    from rplat.fleet import site as site_mod

    p = platform(home)
    ta, tb = make_template(p, "a"), make_template(p, "b", control_hz=50.0)
    inside, go = threading.Event(), threading.Event()
    real = site_mod.ensure_sites

    def slow(*a, **kw):
        if threading.current_thread().name == "A":
            inside.set()
            assert go.wait(10)
        return real(*a, **kw)

    monkeypatch.setattr(site_mod, "ensure_sites", slow)
    out = {}

    def run(name, t):
        try:
            out[name] = create_fleet(platform(home), workspace_id=WS, template=t, n=2, sites=["s1"], prefix="x",
                                     allow_fakes=True)
        except FleetRefused as e:
            out[name] = e

    a = threading.Thread(target=run, args=("A", ta), name="A")
    a.start()
    assert inside.wait(10)
    b = threading.Thread(target=run, args=("B", tb), name="B")
    b.start()
    b.join(0.5)
    assert b.is_alive()  # B waits on the lock A holds
    go.set()
    a.join(30)
    b.join(30)
    assert not isinstance(out["A"], Exception)
    assert isinstance(out["B"], FleetRefused) and "not made from this template" in str(out["B"])
    assert sorted(s.template_id for s in p.meta.find(Station)) == [ta.id, ta.id]


def test_workspaces_stay_isolated(home):
    p = platform(home)
    other = new_id("ws")
    ta = make_template(p)
    tb = make_template(p, ws=other)
    assert ta.id != tb.id
    a = create_fleet(p, workspace_id=WS, template=ta, n=2, sites=["s1"], allow_fakes=True)
    b = create_fleet(p, workspace_id=other, template=tb, n=2, sites=["s1"], allow_fakes=True)
    assert {s.id for s in a.stations}.isdisjoint(s.id for s in b.stations)
    assert {s.id for s in a.sites}.isdisjoint(s.id for s in b.sites)
    assert all(s.workspace_id == other for s in b.stations + b.sites)
    # each workspace sees its own fleet only, and never the other's template
    assert [s.id for s in fleet_stations(p.meta, other, tb)] == [s.id for s in b.stations]
    assert fleet_stations(p.meta, other, ta) == []
    with pytest.raises(TemplateError, match="no template"):
        find_template(p.meta, other, ta.id)
    with pytest.raises(FleetRefused, match="not in workspace"):
        create_fleet(p, workspace_id=other, template=ta, n=2, sites=["s1"], allow_fakes=True)
    assert {s.id for s in scoped(p.meta, other).find(Station)} == {s.id for s in b.stations}


def test_a_same_named_station_in_another_workspace_never_adopts_its_calibration(home):
    # round 1 (Codex): the sim calibration device folder was keyed by station name only, so workspace B's t-01
    # enrolled with workspace A's t-01 offsets
    from rplat.fleet.template import station_dir
    from rplat.station.calibration import SimCalibrationDevice

    p = platform(home)
    a, b = new_id("ws"), new_id("ws")
    sa = create_fleet(p, workspace_id=a, template=make_template(p, ws=a), n=1, sites=["s"],
                      allow_fakes=True).stations[0]
    odd = {"joint_offsets": [0.123] * 6, "gripper_scale": 0.789}
    for folder in (p.workdir("stations", sa.name), station_dir(p, a, sa.id)):  # by name (before) and its own
        SimCalibrationDevice(folder / "device").write_calibration("follower", odd)
    sb = create_fleet(p, workspace_id=b, template=make_template(p, ws=b), n=1, sites=["s"],
                      allow_fakes=True).stations[0]
    assert sb.name == sa.name and sb.id != sa.id
    values = dict(p.meta.get(StationSnapshot, sb.current_snapshot_id).calibrations[0].values)
    assert values["gripper_scale"] != 0.789 and list(values["joint_offsets"]) != odd["joint_offsets"]
    assert station_dir(p, a, sa.id) != station_dir(p, b, sb.id)
    with pytest.raises(TemplateError, match="ws_ and a sta_ id"):
        station_dir(p, "t-01", sb.id)


def test_sites_are_shared_by_name_and_ambiguity_is_refused(home):
    p = platform(home)
    m = scoped(p.meta, WS)
    one = fsite.ensure_sites(m, WS, ["north"])
    assert fsite.ensure_sites(m, WS, ["north"])[0].id == one[0].id
    m.put(Site(workspace_id=WS, name="south"))
    m.put(Site(workspace_id=WS, name="south"))
    with pytest.raises(FleetRefused, match="2 sites are named 'south'"):
        fsite.ensure_sites(m, WS, ["south"])


@pytest.mark.parametrize("n,s,want", [(10, 2, [5, 5]), (10, 3, [4, 3, 3]), (3, 3, [1, 1, 1]), (1, 1, [1])])
def test_sites_get_blocks_as_even_as_can_be(n, s, want):
    got = fsite.assign(n, s)
    assert [got.count(i) for i in range(s)] == want and got == sorted(got)


def test_a_station_moved_off_its_template_is_refused_as_a_fleet_member(home):
    p = platform(home)
    t = make_template(p)
    done = create_fleet(p, workspace_id=WS, template=t, n=2, sites=["s1"], allow_fakes=True)
    p.meta.update(Station, done.stations[0].id, template_id=None)
    with pytest.raises(FleetRefused, match="no longer from template"):
        fleet_stations(p.meta, WS, t)


def test_match_names_every_difference(home):
    p = platform(home)
    t = make_template(p)
    done = create_fleet(p, workspace_id=WS, template=t, n=1, sites=["s1"], allow_fakes=True)
    s = p.meta.get(StationSnapshot, done.stations[0].current_snapshot_id)
    assert match(t, None) == ["no snapshot: the station was never enrolled"]
    other = make_template(p, "fast", control_hz=50.0, safety={"max_speed": 1.0})
    diffs = match(other, s)
    assert any("control rate" in d for d in diffs) and any("max_speed" in d for d in diffs)
    devs = tuple(d.model_copy(update={"adapter": "sim7"}) if d.kind == "arm" else d for d in t.devices)[1:]
    odd = Template(workspace_id=WS, name="odd", devices=devs, safety_profile=dict(t.safety_profile))
    assert set(match(odd, s)) == {"cam_front: on the station, not in the template",
                                  "follower: adapter 'sim6', the template's is 'sim7'"}
    pins = tuple(d.model_copy(update={"params": {"asset_pins": {"sim6_cell.xml": "0" * 64}}}) if d.kind == "arm"
                 else d for d in t.devices)
    assert any("asset files" in d for d in match(Template(workspace_id=WS, name="p", devices=pins,
                                                          safety_profile=dict(t.safety_profile)), s))


def test_a_fleet_id_held_by_a_changed_record_is_refused_never_reused(home):
    p = platform(home)
    t = make_template(p)
    done = create_fleet(p, workspace_id=WS, template=t, n=2, sites=["s1"], allow_fakes=True)
    a, b = done.stations
    p.meta.update(Station, a.id, template_id=None)  # no longer from the template
    with pytest.raises(FleetRefused, match="t-01.*no longer from template"):
        create_fleet(p, workspace_id=WS, template=t, n=2, sites=["s1"], allow_fakes=True)
    p.meta.update(Station, a.id, template_id=t.id, name="renamed")  # its id now holds another name
    with pytest.raises(FleetRefused, match="stored under the name 'renamed'"):
        create_fleet(p, workspace_id=WS, template=t, n=2, sites=["s1"], allow_fakes=True)


def test_a_site_id_held_under_another_name_is_refused(home):
    from rplat.schema import derived_id

    p = platform(home)
    m = scoped(p.meta, WS)
    m.put(Site(id=derived_id("site", WS, "s1"), workspace_id=WS, name="other"))
    with pytest.raises(FleetRefused, match="stored under the name 'other'"):
        fsite.ensure_sites(m, WS, ["s1"])
    assert [s.name for s in m.find(Site)] == ["other"]
