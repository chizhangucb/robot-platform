"""`rplat collect` through the command line, on sim6. The live case is the A07 pass: 20 committed, the gate passes."""

import json
import os
import re

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rplat.adapters.teleop.sim_leader import SimLeader
from rplat.cli import build_app
from rplat.safety import reset_stations


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    reset_stations()
    yield
    reset_stations()


def run(*args):
    return CliRunner().invoke(build_app(), ["collect", "--station", "sim6", *args])


def test_live_collect_twenty_episodes_with_the_scripted_expert():
    r = run("--teleop", "scripted_expert", "-n", "20", "--sim-time", "--json")
    d = json.loads(r.output)
    print(
        f"\n20 episodes: committed {d['committed']}, gate passed {d['gate_passed']}, "
        f"outcomes {sorted(e['outcome'] for e in d['episodes']).count('success')} success of {len(d['episodes'])}"
    )
    print(f"coverage: {d['coverage']['covered']}/{d['coverage']['cells']} cells, counts {d['coverage']['counts']}")
    if proof := os.environ.get("RPLAT_PROOF_DIR"):
        os.makedirs(proof, exist_ok=True)
        open(os.path.join(proof, "a07_live.json"), "w").write(r.output)
    assert r.exit_code == 0, r.output
    assert d["committed"] == 20 and d["gate_passed"] is True and d["stopped"] is None
    assert all(len(v) >= 2 for v in d["labels"].values()) and len(d["labels"]) == 20
    assert d["coverage"]["episodes"] == 20 and sum(d["coverage"]["counts"].values()) == 20


def test_text_output_has_labels_coverage_and_the_gate():
    r = run(
        "--teleop", "sim_leader", "--leader-scripted", "-n", "1", "--episode-s", "1", "--sim-time", "--label", "bench"
    )
    assert r.exit_code == 0, r.output
    assert "teleop:sim_leader" in r.output and "label=bench" in r.output
    assert "coverage of ball placements" in r.output and "gate: PASS" in r.output


def test_an_unknown_teleop_or_a_fake_without_the_switch_does_nothing(tmp_path, monkeypatch):
    assert run("--teleop", "joystick", "-n", "1").exit_code == 2
    monkeypatch.delenv("RPLAT_ALLOW_FAKES")
    r = run("--teleop", "sim_leader", "--leader-scripted", "-n", "1")
    assert r.exit_code == 2 and "fake" in r.output
    assert not (tmp_path / "home" / "sessions").exists()


def test_bad_grid_and_placement_are_usage_errors():
    assert "--grid" in plain(run("--teleop", "sim_leader", "--leader-scripted", "--grid", "0x4").output)
    assert "--placement" in plain(run("--teleop", "sim_leader", "--leader-scripted", "--placement", "nowhere").output)


# ---------------------------------------------------------------- CHI-982: the sim leader's path from the CLI


def leader_file(tmp_path, name="leader.yaml", **over):
    """A leader path file: sim6's scripted ball into tray path, as a person's hand on a leader would move it."""
    from rplat.adapters.robot.sim6 import SCRIPTED_SPEED, SCRIPTED_WAYPOINTS, SO101_JOINTS

    d = {
        "units": "rad",
        "joints": list(SO101_JOINTS),
        "speed": SCRIPTED_SPEED,
        "waypoints": [list(w) for w in SCRIPTED_WAYPOINTS],
        **over,
    }
    for k in [k for k, v in d.items() if v is DROP]:
        del d[k]
    p = tmp_path / name
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return p


DROP = object()


def plain(out: str) -> str:
    """The command's output as one line of words: no colour codes (CI forces colour), no panel borders, no wrapping."""
    return " ".join(re.sub(r"[\u2500-\u257f]", " ", re.sub(r"\x1b\[[0-9;]*m", "", out)).split())


def sessions(tmp_path):
    return sorted((tmp_path / "home" / "sessions").glob("*")) if (tmp_path / "home" / "sessions").exists() else []


def test_sim_leader_without_a_path_is_refused_by_name_and_records_nothing(tmp_path):
    """Before CHI-982 this recorded hold-still episodes that all failed, exit 0."""
    r = run("--teleop", "sim_leader", "-n", "1", "--episode-s", "1", "--sim-time")
    assert r.exit_code == 2, r.output
    assert "--leader-path" in plain(r.output) and "--leader-scripted" in plain(r.output)
    assert "holds still" in plain(r.output)
    assert sessions(tmp_path) == [] and not (tmp_path / "home" / "index").exists()


@pytest.mark.parametrize("how", ["file", "scripted"])
def test_one_successful_episode_with_the_sim_leader(tmp_path, how):
    src = ["--leader-path", str(leader_file(tmp_path))] if how == "file" else ["--leader-scripted"]
    r = run("--teleop", "sim_leader", *src, "-n", "1", "--seed", "0", "--episode-s", "14", "--sim-time", "--json")
    assert r.exit_code == 0, r.output
    d = json.loads(r.output)
    assert d["committed"] == 1 and d["gate_passed"] is True and d["stopped"] is None
    (e,) = d["episodes"]
    assert e["end_reason"] == "finished" and e["outcome"] == "success", e
    assert ["outcome", "success"] in d["labels"][e["episode_id"]]
    assert ["label", "teleop:sim_leader"] in d["labels"][e["episode_id"]]


def test_a_leader_path_is_only_for_the_sim_leader_and_only_one_source(tmp_path):
    f = str(leader_file(tmp_path))
    r = run("--teleop", "scripted_expert", "--leader-path", f, "-n", "1")
    assert r.exit_code == 2 and "only --teleop sim_leader" in plain(r.output)
    r = run("--teleop", "scripted_expert", "--leader-scripted", "-n", "1")
    assert r.exit_code == 2 and "only --teleop sim_leader" in plain(r.output)
    r = run("--teleop", "sim_leader", "--leader-path", f, "--leader-scripted", "-n", "1")
    assert r.exit_code == 2 and "not both" in plain(r.output)
    assert sessions(tmp_path) == []


@pytest.mark.parametrize(
    "over,said",
    [
        ({"units": DROP}, "missing ['units']"),
        ({"units": "deg"}, "units must be 'rad'"),
        ({"units": None}, "units must be 'rad'"),
        ({"speed": DROP}, "missing ['speed']"),
        ({"speed": 0}, "speed must be"),
        ({"speed": float("nan")}, "speed must be"),
        ({"speed": True}, "speed must be"),
        ({"speed": "fast"}, "speed must be"),
        ({"joints": DROP}, "missing ['joints']"),
        ({"joints": []}, "joints must be"),
        ({"joints": ["a", "a", "b", "c", "d", "e"]}, "joints must be"),
        ({"joints": ["", "b", "c", "d", "e", "f"]}, "joints must be"),
        ({"waypoints": []}, "waypoints must be"),
        ({"waypoints": DROP}, "missing ['waypoints']"),
        ({"waypoints": [[0.1] * 5]}, "waypoint 0 must be 6"),
        ({"waypoints": [[0.1] * 5 + [float("nan")]]}, "waypoint 0 must be 6"),
        ({"waypoints": [[0.1] * 5 + [float("inf")]]}, "waypoint 0 must be 6"),
        ({"waypoints": [[0.1] * 5 + [True]]}, "waypoint 0 must be 6"),
        ({"waypoints": [[0.1] * 5 + ["0.1"]]}, "waypoint 0 must be 6"),
        ({"waypoints": [[0.1] * 5 + [None]]}, "waypoint 0 must be 6"),
        ({"tremor": 0.0}, "unknown keys ['tremor']"),
    ],
)
def test_a_bad_leader_path_file_is_refused_by_name_and_records_nothing(tmp_path, over, said):
    r = run("--teleop", "sim_leader", "--leader-path", str(leader_file(tmp_path, **over)), "-n", "1", "--sim-time")
    assert r.exit_code == 2, r.output
    assert said in plain(r.output), r.output
    assert sessions(tmp_path) == [] and not (tmp_path / "home" / "index").exists()


@pytest.mark.parametrize(
    "text,said",
    [
        (None, "cannot read"),
        (b"\xff\xfe", "cannot read"),
        (b"", "must be a mapping"),
        (b"[1, 2]", "must be a mapping"),
        (b"units: rad\nunits: rad\n", "duplicate key"),
        (b"units: [", "not YAML"),
    ],
)
def test_an_unreadable_leader_path_file_is_refused_by_name(tmp_path, text, said):
    p = tmp_path / "leader.yaml"
    if text is not None:
        p.write_bytes(text)
    r = run("--teleop", "sim_leader", "--leader-path", str(p), "-n", "1", "--sim-time")
    assert r.exit_code == 2 and said in plain(r.output), r.output
    assert sessions(tmp_path) == []


def test_a_leader_path_for_another_arms_joints_is_refused_before_any_session(tmp_path):
    f = leader_file(tmp_path, joints=["j1", "j2", "j3", "j4", "j5", "j6"])
    r = run("--teleop", "sim_leader", "--leader-path", str(f), "-n", "1", "--episode-s", "1", "--sim-time")
    assert r.exit_code == 2 and "matched by name" in plain(r.output), r.output
    home = tmp_path / "home"  # refused before the station is touched: no index, no store, no enrolment
    assert sessions(tmp_path) == [] and not (home / "index").exists() and not (home / "meta.db").exists()
    assert not (home / "work").exists() and not (home / "blobs").exists()


def test_leader_scripted_on_an_arm_with_no_scripted_path_is_refused_before_the_station(tmp_path, monkeypatch):
    from rplat.adapters.robot.sim6 import Sim6Arm

    monkeypatch.setattr(Sim6Arm, "SCRIPTED_PATH", None)
    r = run("--teleop", "sim_leader", "--leader-scripted", "-n", "1", "--episode-s", "1", "--sim-time")
    assert r.exit_code == 2 and "states no scripted path" in plain(r.output), r.output
    assert not (tmp_path / "home" / "index").exists() and not (tmp_path / "home" / "meta.db").exists()


@pytest.mark.parametrize("where", ["speed", "waypoint"])
def test_a_number_too_large_for_a_float_is_refused_by_name_not_a_crash(tmp_path, where):
    from rplat.adapters.robot.sim6 import SCRIPTED_WAYPOINTS

    huge = 10**400
    over = {"speed": huge} if where == "speed" else {"waypoints": [[*SCRIPTED_WAYPOINTS[0][:5], huge]]}
    r = run("--teleop", "sim_leader", "--leader-path", str(leader_file(tmp_path, **over)), "-n", "1", "--sim-time")
    assert r.exit_code == 2, r.output
    assert ("speed must be" if where == "speed" else "waypoint 0 must be 6") in plain(r.output), r.output
    assert sessions(tmp_path) == []


def test_the_sim_leader_refuses_a_speed_or_waypoint_that_is_not_a_finite_number():
    for bad in (0, -1.0, float("nan"), float("inf"), True, "0.8", None):
        with pytest.raises(ValueError, match="speed"):
            SimLeader(waypoints=[(0.1,) * 6], speed=bad)
    for bad in (True, "0.1", float("nan"), None):
        with pytest.raises(ValueError, match="waypoint"):
            SimLeader(waypoints=[(0.1,) * 5 + (bad,)])
    with pytest.raises(ValueError, match="tremor"):
        SimLeader(tremor=True)
    with pytest.raises(ValueError, match="speed"):
        SimLeader(waypoints=[(0.1,) * 6], speed=10**400)
    with pytest.raises(ValueError, match="waypoint"):
        SimLeader(waypoints=[(0.1,) * 5 + (10**400,)])
    assert SimLeader(waypoints=[(np.float32(0.1),) * 6], speed=np.float64(0.5)).speed == 0.5


def test_the_web_collect_command_gives_the_sim_leader_its_path():
    """The web Collect action runs ``rplat collect --teleop sim_leader``: it must pass a path, or it is refused."""
    from rplat.api.routes.sessions import collect_command

    kw = {"station": "sim6", "episodes": 1, "workspace_id": "ws", "seed": 0, "member_id": "mem"}
    assert "--leader-scripted" in collect_command(teleop="sim_leader", **kw)
    assert "--leader-scripted" not in collect_command(teleop="scripted_expert", **kw)
