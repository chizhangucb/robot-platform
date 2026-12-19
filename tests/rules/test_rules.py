import subprocess
from pathlib import Path

import pytest
import rules_lib as r

ROOT = Path(__file__).resolve().parents[2]
DASH = r.EM_DASH


def git(cwd, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    return tmp_path


def add(repo, name, text):
    p = repo / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    git(repo, "add", name)


# ---- the real repo ----


def test_repo_has_no_em_dash():
    assert r.em_dash_findings(ROOT) == []


def test_repo_import_boundary():
    assert r.import_boundary_findings(ROOT) == []


def test_import_allowlist_is_empty():
    assert r.IMPORT_ALLOWLIST == frozenset()


def _marked() -> frozenset[str]:
    from rplat import slots
    from rplat.slots.base import motor_write_methods

    return frozenset(n for iface in slots.INTERFACES.values() for n in motor_write_methods(iface))


def test_motor_writes_are_marked():
    assert _marked() == {"act", "reset_scene", "set_torque", "torque_leader", "sync_to", "write_output"}


def test_marked_names_mean_one_thing():
    """The rule matches by name, so no slot interface may use a marked name for anything else."""
    from rplat import slots
    from rplat.slots.base import MOTOR_WRITE

    for iface in slots.INTERFACES.values():
        for k in iface.__mro__:
            for n in _marked() & set(vars(k)):
                assert getattr(vars(k)[n], MOTOR_WRITE, False), f"{k.__name__}.{n} shares a motor-write name"


def test_repo_motor_writes_only_from_system_0():
    assert r.motor_write_findings(ROOT, _marked()) == []


def test_no_file_is_exempt_from_the_motor_write_rule():
    assert r.MOTOR_WRITE_EXEMPT == {}


def test_repo_fake_writes_only_from_conformance():
    assert r.fake_writes_findings(ROOT) == []


def test_every_motor_write_exemption_is_used():
    names = _marked()
    for path, why in r.MOTOR_WRITE_EXEMPT.items():
        assert why and r.motor_write_calls((ROOT / path).read_text(), names), f"{path} no longer needs its exemption"


def test_repo_has_no_secrets():
    assert r.secret_findings(ROOT) == []


def test_repo_env_is_ignored():
    assert r.env_ignore_findings(ROOT) == []


# ---- em dash ----


def test_em_dash_fails_and_names_file(repo):
    add(repo, "docs/a.md", f"one\ntwo {DASH} three\n")
    assert r.em_dash_findings(repo) == ["rule no-em-dash: docs/a.md:2"]


def test_em_dash_passes_on_plain_text_and_binary(repo):
    add(repo, "a.md", "plain - hyphen and -- double\n")
    (repo / "b.bin").write_bytes(b"\xff\xfe" + DASH.encode() + b"\x00")
    git(repo, "add", "b.bin")
    assert r.em_dash_findings(repo) == []


def test_em_dash_ignores_untracked(repo):
    add(repo, "a.md", "ok\n")
    (repo / "untracked.md").write_text(DASH, encoding="utf-8")
    assert r.em_dash_findings(repo) == []


def commit(repo, msg):
    git(repo, "commit", "-q", "--allow-empty", "-m", msg)


def test_commit_message_with_em_dash_fails(repo):
    commit(repo, "base")
    git(repo, "branch", "base")
    commit(repo, f"bad {DASH} subject")
    found = r.commit_message_findings(repo, "base")
    assert len(found) == 1 and found[0].startswith("rule no-em-dash: commit message ")


def test_commit_message_clean_passes(repo):
    commit(repo, "base")
    git(repo, "branch", "base")
    commit(repo, "good subject\n\nbody - fine")
    assert r.commit_message_findings(repo, "base") == []


def test_commit_before_base_is_not_scanned(repo):
    commit(repo, f"old {DASH} history")
    git(repo, "branch", "base")
    commit(repo, "new")
    assert r.commit_message_findings(repo, "base") == []


# ---- import boundary ----


def src(repo, name, text):
    add(repo, f"src/rplat/{name}", text)


def test_import_boundary_fails_on_vendor_import_outside_adapters(repo):
    src(repo, "eval/x.py", "import boto3\n")
    assert r.import_boundary_findings(repo, frozenset()) == [
        "rule import-boundary: src/rplat/eval/x.py imports boto3 outside rplat.adapters"
    ]


def test_import_boundary_catches_from_and_lazy_imports(repo):
    src(repo, "a.py", "from sqlalchemy.orm import sessionmaker\n")
    src(repo, "b.py", "def f():\n    import torch.nn\n")
    assert set(r.vendor_imports(repo)) == {"src/rplat/a.py", "src/rplat/b.py"}


def test_import_boundary_ignores_strings_comments_and_relative(repo):
    src(repo, "a.py", "# import boto3\nx = 'import torch'\nfrom . import mcap\n")
    assert r.import_boundary_findings(repo, frozenset()) == []


def test_import_boundary_allows_adapters(repo):
    src(repo, "adapters/s3.py", "import boto3\n")
    assert r.import_boundary_findings(repo, frozenset()) == []


def test_import_boundary_allowlisted_violator_passes(repo):
    src(repo, "store/meta.py", "import sqlalchemy\n")
    assert r.import_boundary_findings(repo, frozenset({"src/rplat/store/meta.py"})) == []


def test_import_boundary_fails_when_allowlisted_file_is_clean(repo):
    src(repo, "store/meta.py", "import json\n")
    found = r.import_boundary_findings(repo, frozenset({"src/rplat/store/meta.py"}))
    assert found == [
        "rule import-boundary: src/rplat/store/meta.py no longer violates, remove it from IMPORT_ALLOWLIST"
    ]


def test_import_boundary_fails_when_allowlisted_file_is_gone(repo):
    src(repo, "other.py", "x = 1\n")
    assert r.import_boundary_findings(repo, frozenset({"src/rplat/store/gone.py"}))


def test_vendor_list_covers_required_sdks():
    required = "boto3 botocore sqlalchemy anthropic openai mujoco pymodbus asyncua lerobot torch mcap zmq supabase"
    assert set(required.split()) <= r.VENDOR_SDKS


# ---- secrets ----

FAKE = {
    "aws": "AK" + "IA" + "ABCDEFGHIJKLMNOP",
    "sk": "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0k1",
    "jwt": "ey" + "Jhbgci0iJIUzI1NiJ9." + "ey" + "Jyb2xlIjoic2VydmljZSJ9." + "abcDEF123_-xyz789",
    "pem": "-----BEGIN " + "RSA PRIVATE KEY-----",
}


@pytest.mark.parametrize("kind", FAKE)
def test_secret_fails_and_names_file(repo, kind):
    add(repo, "cfg.txt", f"line\nvalue={FAKE[kind]}\n")
    found = r.secret_findings(repo)
    assert len(found) == 1 and "cfg.txt:2" in found[0] and "no-secrets" in found[0]


def test_secret_passes_on_ordinary_text(repo):
    add(repo, "cfg.txt", "task-list sk-short AKIA_lower eyJ-not-a-token\nSUPABASE_KEY=\n")
    assert r.secret_findings(repo) == []


def test_env_not_ignored_fails(repo):
    add(repo, "a.txt", "x")
    assert r.env_ignore_findings(repo) == ["rule no-secrets: .env is not git-ignored"]


def test_env_ignored_passes(repo):
    add(repo, ".gitignore", ".env\n")
    assert r.env_ignore_findings(repo) == []


def test_env_tracked_fails(repo):
    add(repo, ".gitignore", ".env\n")
    (repo / ".env").write_text("A=b")
    git(repo, "add", "-f", ".env")
    assert "rule no-secrets: .env is tracked" in r.env_ignore_findings(repo)


# ---- motor writes ----

NAMES = frozenset({"act", "sync_to", "torque_leader"})


def test_motor_write_outside_system_0_fails_and_names_file(repo):
    src(repo, "station/loop.py", "def run(robot, t):\n    robot.act(t)\n")
    src(repo, "adapters/simulator/x.py", "def roll(r):\n    getattr(r, 'sync_to')([0])\n")
    assert r.motor_write_findings(repo, NAMES, {}) == [
        "rule motor-write: src/rplat/adapters/simulator/x.py:2 uses sync_to; only rplat.safety (System 0) may",
        "rule motor-write: src/rplat/station/loop.py:2 uses act; only rplat.safety (System 0) may",
    ]


def test_motor_write_inside_system_0_or_exempt_passes(repo):
    src(repo, "safety/gate.py", "def go(robot, t):\n    robot.act(t)\n")
    add(repo, "tests/test_x.py", "def test(r):\n    r.torque_leader(True)\n")
    src(repo, "policy.py", "def f(p):\n    p.infer(1)\n    x = 'act'\n")
    assert r.motor_write_findings(repo, NAMES, {"tests/test_x.py": "why"}) == []


@pytest.mark.parametrize(
    "code",
    [
        "robot.act(t)",
        "getattr(robot, 'act')(t)",
        "getattr(robot, 'act', None)(t)",
        "builtins.getattr(robot, 'act')(t)",
        "f = robot.act\nf(t)",
        "functools.partial(robot.act, t)()",
        "d = {'go': robot.act}",
        "super().act(t)",
        "Robot.act(robot, t)",
        "list(map(robot.act, chunk))",
        "async def f():\n    await asyncio.to_thread(robot.act, t)",
        "ex.submit(robot.act, t)",
        "loop.run_in_executor(None, robot.act, t)",
        "threading.Thread(target=plc.write_output, args=('belt', True)).start()",
        "Loop(on_action=robot.act)",
        "operator.methodcaller('sync_to', q)(leader)",
        "operator.attrgetter('torque_leader')(leader)(True)",
        "type(robot).__dict__['act'](robot, t)",
        "inspect.getattr_static(robot, 'act')(robot, t)",
        "robot.act = other",
    ],
)
def test_motor_write_rule_catches_every_reference(code):
    assert r.motor_write_calls(code, NAMES | {"write_output"}), code


@pytest.mark.parametrize(
    "code",
    [
        "class R:\n    def act(self, t):\n        pass",
        "policy.infer(obs)\nx = 'act'\nprint('sync_to')",
        "f.write(data)\nmetrics.write('x', 1.0, {})",
    ],
)
def test_motor_write_rule_leaves_other_code_alone(code):
    assert r.motor_write_calls(code, NAMES | {"write_output"}) == []


@pytest.mark.parametrize(
    "code",
    [
        "from rplat.safety.conformance import fake_act",
        "from rplat.safety import conformance",
        "import rplat.safety.conformance as c",
        "importlib.import_module('rplat.safety.conformance')",
        "import rplat.safety\nrplat.safety.conformance.fake_act(r, t)",
        "from rplat import safety\nsafety.conformance.fake_act(r, t)",
        "from ..safety import conformance",
        "from ..safety.conformance import fake_act",
        "from .. import safety\nsafety.conformance.fake_act(r, t)",
    ],
)
def test_fake_writes_outside_conformance_fail(repo, code):
    src(repo, "station/loop.py", code + "\n")
    add(repo, "tests/conformance/test_x.py", code + "\n")
    assert r.fake_writes_findings(repo) == [
        "rule motor-write: src/rplat/station/loop.py imports rplat.safety.conformance; only tests/conformance may"
    ]


def test_fake_writes_rule_leaves_other_safety_imports_alone(repo):
    src(repo, "station/loop.py", "from rplat.safety import System0\nfrom rplat import safety\n")
    assert r.fake_writes_findings(repo) == []


# ---- bus writes under the slot methods (B13 round 1) ----

SNEAK = """def sneak(robot, leader, goal):
    robot._arm.write_goal(goal)
    robot._arm.write_torque(False)
    robot._arm.need().transact([], what="x")
    robot._arm.bus.sync_write(42, {1: b"\\x00\\x08"})
    leader._leader._write_goal(goal)
"""


def test_a_bus_write_outside_the_adapters_and_system_0_fails_and_names_it(repo):
    src(repo, "station/sneak.py", SNEAK)
    found = r.bus_write_findings(repo, {})
    assert [f.split(" uses ")[1].split(";")[0] for f in found] == [
        "bus write write_goal",
        "bus write write_torque",
        "bus write transact",
        "bus write sync_write",
        "bus write _write_goal",
    ]
    assert all(f.startswith("rule motor-write: src/rplat/station/sneak.py:") for f in found)


def test_a_bus_write_inside_the_adapters_system_0_or_an_exempt_bus_test_passes(repo):
    src(repo, "adapters/robot/arm.py", SNEAK)
    src(repo, "safety/gate.py", SNEAK)
    add(repo, "tests/bus/test_x.py", SNEAK)
    assert r.bus_write_findings(repo, {"tests/bus/": "why"}) == []
    assert len(r.bus_write_findings(repo, {})) == 5


def test_repo_bus_writes_only_from_adapters_and_system_0():
    assert r.bus_write_findings(ROOT) == []


def test_every_bus_write_exemption_is_used():
    for prefix, why in r.BUS_WRITE_EXEMPT.items():
        paths = [p for p in r.tracked_files(ROOT) if r.rel(ROOT, p).startswith(prefix) and p.suffix == ".py"]
        assert why and any(r.motor_write_calls(p.read_text(), r.BUS_WRITE_NAMES) for p in paths), (
            f"{prefix} no longer needs its exemption"
        )


def test_motor_write_through_a_helper_module_is_caught(repo):
    src(repo, "station/entry.py", "from helper import dispatch\ndef run(robot):\n    dispatch(robot.act, [0.1])\n")
    src(repo, "station/helper.py", "def dispatch(robot, action):\n    robot.act(action)\n")
    src(repo, "station/alias.py", "def run(robot):\n    send = robot.act\n    send([0.1])\n")
    src(repo, "station/derived.py", "class D(Base):\n    def act(self, a):\n        super().act(a)\n")
    found = r.motor_write_findings(repo, NAMES, {})
    assert [f.split(":")[1].strip() for f in found] == [
        "src/rplat/station/alias.py",
        "src/rplat/station/derived.py",
        "src/rplat/station/entry.py",
        "src/rplat/station/helper.py",
    ]


# ---- tests-only safety resets (CHI-1178) ----


def test_repo_src_never_calls_a_tests_only_safety_reset():
    assert r.safety_reset_findings(ROOT) == []


def test_every_safety_reset_home_is_used():
    for path, why in r.TEST_ONLY_RESET_HOME.items():
        assert why and r.safety_reset_uses((ROOT / path).read_text()), f"{path} no longer needs its exemption"


def test_a_production_round_calling_reset_stations_fails_and_names_it(repo):
    """Main before CHI-1178: a round and a regression check reset every station in the process."""
    src(
        repo,
        "improve/round.py",
        "def collect_step(p):\n    from rplat.safety import reset_stations\n\n    reset_stations()\n",
    )
    src(repo, "eval/regression.py", "import rplat.safety\n\ndef run():\n    rplat.safety.reset_stations()\n")
    add(repo, "tests/improve/conftest.py", "from rplat.safety import reset_stations\nreset_stations()\n")
    found = r.safety_reset_findings(repo, {})
    assert [f.split(" uses ")[0] for f in found] == [
        "rule test-only-reset: src/rplat/eval/regression.py:4",
        "rule test-only-reset: src/rplat/improve/round.py:2",
        "rule test-only-reset: src/rplat/improve/round.py:4",
    ]
    assert all("reset_stations, a safety reset for tests only" in f for f in found)


@pytest.mark.parametrize(
    "code",
    [
        "from rplat.safety import reset_stations",
        "from rplat.safety.stations import reset_stations as tidy",
        "from rplat import safety\nsafety.reset_stations()",
        "import rplat.safety.stations as st\nst.reset_stations()",
        "f = rplat.safety.reset_stations\nf()",
        "getattr(safety, 'reset_stations')()",
        "operator.methodcaller('reset_stations')(safety)",
        "vars(safety)['reset_stations']()",
        "atexit.register(safety.reset_stations)",
        "from rplat.safety.stations import _PARTS",
        "stations._PARTS.clear()",
        "from rplat.safety import SPENT\nSPENT.clear()",
        "rplat.safety.tokens.SPENT.clear()",
        "self.ledger.clear()",
        "getattr(SPENT, 'clear')()",
        "TokenLedger.clear(SPENT)",
    ],
)
def test_the_safety_reset_rule_catches_every_reference(code):
    assert r.safety_reset_uses(code + "\n"), code


@pytest.mark.parametrize(
    "code",
    [
        "from rplat.safety import SPENT, forget_station, station_latch\nstation_latch(s).is_set\nforget_station(s)",
        "seen.clear()\nself._cache.clear()\nevents.clear()",
        "SPENT.consume(t, e, n)\nSPENT.own_store(s, d)",
        "x = 'reset_stations is for tests'",
        "def reset_stations_of_mine():\n    pass",
    ],
)
def test_the_safety_reset_rule_leaves_other_code_alone(code):
    assert r.safety_reset_uses(code + "\n") == [], code


def test_the_safety_reset_rule_scans_only_src(repo):
    add(repo, "tests/safety/conftest.py", "from rplat.safety import reset_stations\nreset_stations()\n")
    add(repo, "scripts/x.py", "from rplat.safety import SPENT\nSPENT.clear()\n")
    assert r.safety_reset_findings(repo, {}) == []
