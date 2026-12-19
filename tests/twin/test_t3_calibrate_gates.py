"""T3 (CHI-996, CHI-997, CHI-1000): a gate result carries its evidence source, a hand-edited sysid.json is refused,
the saved fit is re-run before it backs a contact pass, a scale range on a 0 value is refused by name, and calibrate
says how to set a time step it cannot run. Each test failed on origin/main before the fix."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from b08_helpers import good_geom
from sysid_helpers import make_trials, real, specs, toy, toy_extra

from typer.testing import CliRunner

from rplat.adapters.robot import _sim6_trials as live
from rplat.cli import build_app
from rplat.cli.twin import BASE_SCENE, _check_sysid_evidence
from rplat.twin import sysid
from rplat.twin.gates import HAND_WRITTEN, GateError, GateResult, TwinState, contact_gate, geometry_gate
from rplat.twin.randomize import Randomization, RandomizationError
from rplat.twin.sysid import SysIdError, SysIdResult, identify


def _fit(scene, seed=1):
    trials = make_trials(24)
    return identify(
        scene, toy, specs(), trials, real(trials), seed=seed, tolerance=0.01, sim_config=live.effective_config
    )


@pytest.fixture(scope="module")
def two_fits(trial_scene):
    """Two usable fits on the same scene (different splits, so different run ids) and the scene each makes."""
    a, b = _fit(trial_scene, 1), _fit(trial_scene, 2)
    assert a.usable and b.usable and a.run_id != b.run_id, (a.blockers, b.blockers)
    return trial_scene, a, b


@pytest.fixture
def toy_station(monkeypatch):
    """The CLI's stand-in station simulator replaced by the toy the fits were made with."""
    monkeypatch.setattr(live, "simulate", toy)


def _twin_dir(tmp_path, r, base):
    t = SimpleNamespace(dir=Path(tmp_path), name="sim6")
    (t.dir / "sysid.json").write_text(r.to_json())
    (t.dir / BASE_SCENE).write_text(base.to_yaml())
    return t


def _evidence(r, scene):
    return {
        "scene_digest": scene.digest(),
        "run_id": r.run_id,
        "predicted": list(r.heldout_predicted),
        "observed": list(r.heldout_observed),
        "tolerance": r.tolerance,
    }


# ---------------------------------------------------------------------------------- CHI-997 the source travels with it


def test_a_contact_check_result_carries_the_fit_it_was_checked_with(two_fits):
    base, a, _b = two_fits
    res = sysid.contact_check(a, base, sysid.apply(base, a), live.effective_config)
    assert res.source == f"sysid:{a.run_id}" and res.passed
    assert contact_gate(base, [0.1] * 6, [0.1] * 6, 0.01).source == HAND_WRITTEN


def test_a_result_checked_against_fit_a_cannot_be_recorded_as_fit_b(two_fits):
    base, a, b = two_fits
    made = sysid.apply(base, a)
    res = sysid.contact_check(a, base, made, live.effective_config)
    st = TwinState()
    st.record(geometry_gate(made, good_geom(made, off=0), 0.001), made.digest())
    with pytest.raises(TypeError):
        st.record(res, made.digest(), f"sysid:{b.run_id}")  # no separate source to give
    st.record(res, made.digest())
    assert st.source("contact") == f"sysid:{a.run_id}"
    back = TwinState.from_json(st.to_json())
    assert back.source("contact") == f"sysid:{a.run_id}" and back.source("geometry") == HAND_WRITTEN


def test_a_gate_result_refuses_a_source_its_gate_cannot_have(trial_scene):
    good = contact_gate(trial_scene, [0.1] * 6, [0.1] * 6, 0.01)
    for bad in ("sysid:other", "", None, "calibrated"):
        with pytest.raises(GateError, match="evidence source"):
            GateResult(**{**good.__dict__, "source": bad})
    geo = geometry_gate(trial_scene, good_geom(trial_scene, off=0), 0.001)
    with pytest.raises(GateError, match="evidence source"):
        GateResult(**{**geo.__dict__, "source": "sysid:sysid-0123456789ab"})  # only contact evidence comes from a fit


def test_a_gate_record_with_a_second_source_inside_the_result_is_refused(trial_scene):
    """gates.json keeps the source beside the result, as before; a copy inside the result could disagree with it."""
    st = TwinState()
    st.record(geometry_gate(trial_scene, good_geom(trial_scene, off=0), 0.001), trial_scene.digest())
    d = json.loads(st.to_json())
    assert "source" not in d["results"]["geometry"]["result"] and d["results"]["geometry"]["source"] == HAND_WRITTEN
    d["results"]["geometry"]["result"]["source"] = HAND_WRITTEN
    with pytest.raises(GateError, match="beside the result"):
        TwinState.from_json(json.dumps(d))


def test_the_gate_record_is_written_whole(tmp_path, trial_scene, monkeypatch):
    """A failed write leaves the old gates.json, never a half-written one."""
    path = tmp_path / "gates.json"
    st = TwinState()
    st.record(geometry_gate(trial_scene, good_geom(trial_scene, off=0), 0.001), trial_scene.digest())
    st.save(path)
    before = path.read_text()
    st.record(contact_gate(trial_scene, [0.1] * 6, [0.1] * 6, 0.01), trial_scene.digest())

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(OSError):
        st.save(path)
    assert path.read_text() == before and [p.name for p in tmp_path.iterdir()] == ["gates.json"]


# ---------------------------------------------------------------------------------- CHI-1000 a hand-edited sysid.json


@pytest.mark.parametrize(
    "field,edit",
    [
        ("fitted", lambda v: [v[0] * 1.01, v[1]]),
        ("std_err", lambda v: [x / 2 for x in v]),
        ("heldout_predicted", lambda v: [x + 1e-4 for x in v]),
        ("fit_predicted", lambda v: [x + 1e-4 for x in v]),
        ("max_corr", lambda v: [x / 2 for x in v]),
        ("optimizer_status", lambda v: 1 if v != 1 else 2),
    ],
)
def test_a_hand_edited_result_file_no_longer_matches_its_run_id(two_fits, field, edit):
    _base, a, _b = two_fits
    d = json.loads(a.to_json())
    d[field] = edit(d[field])
    with pytest.raises(SysIdError, match="run id"):
        SysIdResult.from_json(json.dumps(d))


def test_the_run_id_still_names_the_same_inputs_and_leaves_the_clock_out(two_fits):
    _base, a, _b = two_fits
    d = json.loads(a.to_json())
    d["elapsed_s"] = a.elapsed_s + 1.0
    assert SysIdResult.from_json(json.dumps(d)).run_id == a.run_id
    assert SysIdResult.from_json(a.to_json()) == a


def test_a_hand_edited_sysid_json_backs_no_contact_pass(tmp_path, two_fits, toy_station):
    base, a, _b = two_fits
    made = sysid.apply(base, a)
    t = _twin_dir(tmp_path, a, base)
    assert _check_sysid_evidence(t, made, _evidence(a, made)).source == f"sysid:{a.run_id}"
    d = json.loads(a.to_json())
    d["std_err"] = [x / 2 for x in d["std_err"]]
    (t.dir / "sysid.json").write_text(json.dumps(d))
    with pytest.raises(GateError, match="no usable saved fit"):
        _check_sysid_evidence(t, made, _evidence(a, made))


def test_the_gate_runs_the_saved_fit_again_before_it_backs_a_contact_pass(tmp_path, two_fits, monkeypatch):
    """SysIdResult.verify: a fit whose stored predictions are not what the station's simulator gives (here the
    simulator has a term the fit never saw) is refused, whatever its file says."""
    base, a, _b = two_fits
    made = sysid.apply(base, a)
    t = _twin_dir(tmp_path, a, base)
    monkeypatch.setattr(live, "simulate", toy_extra)
    with pytest.raises(GateError, match="does not hold when its trials are run again"):
        _check_sysid_evidence(t, made, _evidence(a, made))


def test_hand_written_contact_evidence_gives_a_hand_written_result(tmp_path, two_fits):
    base, a, _b = two_fits
    t = _twin_dir(tmp_path, a, base)
    res = _check_sysid_evidence(t, base, {"predicted": [0.1] * 6, "observed": [0.1] * 6, "tolerance": 0.01})
    assert res.source == HAND_WRITTEN and res.gate == "contact" and res.passed


def test_the_one_way_format_and_the_standin_physics_are_written_down():
    """CHI-1000: the ADR says the B09 scene.yaml and gates.json change is one way and what a revert strands; the
    calibrate help says the stand-in always runs at -9.81 and 0.5 ms."""
    adr = Path(__file__).parents[2] / "docs" / "adr" / "0018-twin-files-are-one-way.md"
    text = " ".join(adr.read_text(encoding="utf-8").split())
    for must in ("scene.yaml", "gates.json", "sysid.json", "one way", "revert"):
        assert must in text, must
    import typer

    cmd = typer.main.get_command(build_app()).commands["twin"].commands["calibrate"]  # its --help text, unrendered
    helptext = " ".join(cmd.help.split())
    assert "-9.81 m/s^2 and 0.5 ms" in helptext and "wrong gravity measurement still passes" in helptext, helptext


# ---------------------------------------------------------------------------------- CHI-996 randomize scale at 0


@pytest.mark.parametrize("key,index", [("physics.joint.elbow_flex.armature", None), ("physics.ball.friction", 0)])
def test_a_scale_range_on_a_zero_value_is_refused_by_name(trial_scene, key, index):
    """Any scale of 0 is 0: before, the range drew 0 every time and said nothing."""
    scene = (
        trial_scene.with_value(key, 0.0, "measured", "zero")
        if index is None
        else trial_scene.with_element(key, index, 0.0, "measured", "zero")
    )
    rng = {"key": key, "low": 0.8, "high": 1.2, "mode": "scale", **({} if index is None else {"index": index})}
    cfg = Randomization.build({"seed": 1, "ranges": [rng]})
    name = key if index is None else f"{key}[{index}]"
    with pytest.raises(RandomizationError, match=re.escape(name) + r" is 0 in the scene.*absolute"):
        cfg.sample(scene, 0)
    with pytest.raises(RandomizationError, match="is 0 in the scene"):
        cfg.check(scene)
    assert cfg.sample(trial_scene, 0)  # the same range on a value that is not 0 still works
    absolute = Randomization.build({"seed": 1, "ranges": [{**rng, "mode": "absolute", "low": 0.0, "high": 0.01}]})
    assert absolute.sample(scene, 0)  # and so does the way the refusal points to


# ---------------------------------------------------------------------------------- the gate holds the scene lock


def _lock_held(lock_path):
    """Whether someone else holds the twin's scene lock: a second, non-blocking try on a new descriptor."""
    import fcntl

    with open(lock_path, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
        return False


def test_the_gate_reads_the_scene_and_writes_gates_json_under_the_scene_lock(tmp_path, monkeypatch):
    """B11's scene lock: calibrate, measure and promote change the scene under it, so the gate's check (scene and saved
    fit read) and its act (gates.json written) must sit inside one hold of it, or a writer can land in between."""
    from rplat.cli import twin as cli_twin

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    runner = CliRunner()
    assert runner.invoke(build_app(), ["twin", "build", "sim6"]).exit_code == 0
    stand = tmp_path / "stand"
    assert runner.invoke(build_app(), ["twin", "standin", "sim6", "--out", str(stand)]).exit_code == 0
    lock = next((tmp_path / "home").rglob("scene.yaml")).parent / ".scene.lock"
    seen = []
    load, save = cli_twin._Twin.load, TwinState.save
    monkeypatch.setattr(cli_twin._Twin, "load", lambda self: (seen.append(("load", _lock_held(lock))), load(self))[1])
    monkeypatch.setattr(TwinState, "save", lambda self, p: (seen.append(("save", _lock_held(lock))), save(self, p))[1])
    r = runner.invoke(build_app(), ["twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json")])
    assert r.exit_code == 0 and "geometry: pass" in r.output, r.output
    assert ("save", True) in seen and seen[0] == ("load", True), seen
    assert not _lock_held(lock)  # and let go after
