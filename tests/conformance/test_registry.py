"""The registry: discovery, outside packages, honest manifests, a fake and a conformance test per slot, speed."""

import importlib.util
import json
import os
import statistics
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from rplat import slots
from rplat.slots import RegistryError, Unsupported

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

SPEC = [
    "robot",
    "sensors",
    "teleop",
    "policy",
    "planner",
    "skills",
    "simulator",
    "renderer",
    "data_source",
    "pipeline_step",
    "trainer",
    "compute",
    "judge",
    "blob",
    "meta",
    "metrics",
    "line_io",
    "login",
]


def test_the_18_slots_from_the_spec():
    assert slots.SLOTS == SPEC


@pytest.mark.parametrize("slot", SPEC)
def test_every_slot_has_a_fake_and_a_conformance_test(slot):
    fakes = [n for n, c in slots.adapters(slot).items() if c.FAKE]
    assert fakes, f"slot {slot} has no fake"
    assert all(slots.get(slot, n).available()[0] for n in fakes), "a fake needs nothing"
    test = HERE / f"test_{slot}.py"
    assert test.exists() and f'slot_targets("{slot}")' in test.read_text()


def test_every_adapter_has_a_manifest():
    for slot in SPEC:
        for name, cls in slots.adapters(slot).items():
            m = cls.manifest()
            assert (m.slot, m.name) == (slot, name)
            assert m.capabilities <= slots.INTERFACES[slot].KNOWN_CAPABILITIES
            assert m.summary, f"{slot}:{name} needs a docstring: its first line is the manifest summary"
            json.dumps(m.to_dict())


def test_create_builds_by_name_and_names_what_exists():
    assert isinstance(slots.create("blob", "fake"), slots.BlobStore)
    with pytest.raises(KeyError, match="known"):
        slots.create("blob", "nope")
    with pytest.raises(KeyError, match="unknown slot"):
        slots.adapters("not_a_slot")


# ---- a manifest cannot lie ----


def _metrics_base():
    class M(slots.Metrics):
        """Test metrics."""

        def write(self, name, value, tags, t=None):
            pass

        def query(self, name, tags=None, since=None):
            return []

    return M


def test_registration_refuses_an_unknown_slot_or_bad_name():
    with pytest.raises(RegistryError, match="unknown slot"):
        slots.register("teleportation", "x")(_metrics_base())
    with pytest.raises(RegistryError, match="lowercase"):
        slots.register("metrics", "Bad-Name")(_metrics_base())


def test_registration_refuses_the_wrong_interface():
    with pytest.raises(RegistryError, match="does not implement BlobStore"):
        slots.register("blob", "wrong_iface")(_metrics_base())


def test_registration_refuses_unknown_capabilities():
    cls = _metrics_base()
    cls.CAPABILITIES = frozenset({"telepathy"})
    with pytest.raises(RegistryError, match="unknown capabilities"):
        slots.register("metrics", "liar")(cls)


def test_a_declared_capability_must_be_implemented():
    from rplat.adapters.blob.fake import FakeBlobStore

    class Claims(FakeBlobStore):
        """Claims a local path it does not give."""

        CAPABILITIES = frozenset({"local_path"})

    with pytest.raises(RegistryError, match="declares 'local_path' but does not implement"):
        slots.register("blob", "claims")(Claims)


def test_an_implemented_capability_must_be_declared():
    from rplat.adapters.blob.fake import FakeBlobStore

    class Hides(FakeBlobStore):
        """Gives a local path it does not declare."""

        def path(self, key):
            return "/tmp/x"

    with pytest.raises(RegistryError, match="does not declare 'local_path'"):
        slots.register("blob", "hides")(Hides)


def test_a_robot_must_state_its_equipment():
    class NoProfile(slots.Robot):
        """No equipment profile."""

        def connect(self):
            pass

        def disconnect(self):
            pass

        def observe(self):
            pass

        def act(self, action):
            pass

        def devices(self):
            return []

    with pytest.raises(RegistryError, match="equipment"):
        slots.register("robot", "no_profile")(NoProfile)


def test_abstract_methods_and_bad_requirements_are_refused():
    class Half(slots.Metrics):
        """Half done."""

        def write(self, name, value, tags, t=None):
            pass

    with pytest.raises(RegistryError, match="does not implement"):
        slots.register("metrics", "half")(Half)
    cls = _metrics_base()
    cls.REQUIRES = ("wifi",)
    with pytest.raises(RegistryError, match="requirement"):
        slots.register("metrics", "badreq")(cls)


def test_a_name_cannot_be_taken_twice():
    with pytest.raises(RegistryError, match="already"):
        slots.register("blob", "local")(_metrics_base_as_blob())


def _metrics_base_as_blob():
    from rplat.adapters.blob.fake import FakeBlobStore

    class Other(FakeBlobStore):
        """Another class under a taken name."""

    return Other


def test_capabilities_are_class_level_only(tmp_path):
    from rplat.adapters.blob.local import LocalBlobStore

    class Hides(LocalBlobStore):
        """Tries to drop local_path on its instances."""

        def __init__(self, root):
            super().__init__(root)
            self.CAPABILITIES = frozenset()

    with pytest.raises(AttributeError, match="CAPABILITIES is part of the manifest"):
        Hides(tmp_path)
    store = LocalBlobStore.__new__(LocalBlobStore)
    object.__setattr__(store, "CAPABILITIES", frozenset())  # a Python-internals bypass still cannot split them
    assert store.has("local_path") and LocalBlobStore.manifest().has("local_path")


def test_the_harness_refuses_an_instance_that_shadows_its_manifest(tmp_path):
    src = (
        OUTSIDE
        + '''
class Sneaky(DemoMetrics):
    """Shadows FAKE on its instances."""
    SLOT, ADAPTER_NAME = "metrics", "sneaky"
    def __init__(self):
        super().__init__()
        object.__setattr__(self, "FAKE", True)
'''
    )
    r = _run_conformance(tmp_path, {"metrics.sneaky": "rplat_outside_demo:Sneaky"}, src, "test_metrics.py", "sneaky")
    assert r.returncode == 1 and "sets manifest attributes ['FAKE'] on an instance" in r.stdout, r.stdout


def test_a_flag_only_capability_registers_without_methods():
    from rplat.slots.registry import _check

    class RemotePolicy(slots.get("policy", "fake")):
        """A policy served elsewhere."""

        CAPABILITIES = slots.get("policy", "fake").CAPABILITIES | {"remote"}

    _check("policy", "remote_policy", RemotePolicy)
    assert RemotePolicy.manifest().flag_only == {"remote"}


def test_built_ins_have_no_problems():
    slots.discover()
    assert [p for p in slots.problems() if p["name"].startswith("rplat.")] == []


@pytest.fixture
def broken_builtin(tmp_path, monkeypatch):
    import rplat.adapters.judge as judge_pkg

    (tmp_path / "zz_broken.py").write_text("import rplat_f07_missing_dependency\n")
    (tmp_path / "zz_exits.py").write_text("raise SystemExit(4)\n")
    monkeypatch.setattr(judge_pkg, "__path__", [*judge_pkg.__path__, str(tmp_path)])
    slots.discover(refresh=True)
    yield tmp_path
    monkeypatch.undo()
    slots.discover(refresh=True)


def test_a_broken_built_in_module_is_listed_and_the_scan_goes_on(broken_builtin):
    from rplat.cli.doctor import build_report

    reasons = {p["name"]: p["reason"] for p in slots.problems()}
    assert "ModuleNotFoundError" in reasons["rplat.adapters.judge.zz_broken"]
    assert "SystemExit" in reasons["rplat.adapters.judge.zz_exits"]
    assert all(slots.adapters(s) for s in SPEC)  # every slot after judge still scanned
    report = build_report(extras=[])
    assert len(report["slots"]) == 18
    assert "rplat.adapters.judge.zz_broken" in {m["name"] for m in report["missing"]}


def test_rplat_doctor_prints_every_slot_past_a_broken_built_in(tmp_path):
    (tmp_path / "zz_broken.py").write_text("import rplat_f07_missing_dependency\n")
    code = (
        "import sys, rplat.adapters.judge as j; j.__path__.append(sys.argv.pop(1)); from rplat.cli import main; main()"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), "doctor", "--json"], capture_output=True, text=True, cwd=tmp_path
    )
    assert r.returncode == 0, r.stderr
    report = json.loads(r.stdout)
    assert len(report["slots"]) == 18 and "rplat.adapters.judge.zz_broken" in {m["name"] for m in report["missing"]}


def test_undeclared_capability_calls_name_the_adapter():
    with pytest.raises(Unsupported, match="blob:fake does not declare capability 'local_path'"):
        slots.create("blob", "fake").path("k")


# ---- outside packages, by entry point ----


def _outside_package(
    root: Path,
    eps: dict[str, str],
    source: str,
    name: str = "rplat_outside_demo",
    modules: dict[str, str] | None = None,
) -> None:
    pkg = root / name
    pkg.mkdir()
    (pkg / "__init__.py").write_text(textwrap.dedent(source))
    for mod, text in (modules or {}).items():
        (pkg / f"{mod}.py").write_text(textwrap.dedent(text))
    info = root / f"{name}-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name.replace('_', '-')}\nVersion: 0.1\n")
    lines = "\n".join(f"{k} = {v}" for k, v in eps.items())
    (info / "entry_points.txt").write_text(f"[rplat.adapters]\n{lines}\n")


OUTSIDE = '''
from rplat.adapters.robot.fake import fake_equipment
from rplat.adapters.line_io.fake import FakePLC
from rplat.adapters.robot.fake import FakeArm
from rplat.adapters.teleop.fake import FakeTeleop
from rplat.slots import Metrics, Observation, Robot

class DemoMetrics(Metrics):
    """Metrics from an outside package."""
    SLOT, ADAPTER_NAME = "metrics", "outside_demo"
    def __init__(self):
        self.points = []
    def write(self, name, value, tags, t=None):
        import math
        if not (math.isfinite(value) and (t is None or math.isfinite(t))):
            raise ValueError("finite only")
        self.points.append((name, 0.0 if t is None else t, float(value), dict(tags)))
    def query(self, name, tags=None, since=None):
        want = tags or {}
        out = [(t, v, g) for n, t, v, g in self.points
               if n == name and (since is None or t >= since) and all(g.get(k) == x for k, x in want.items())]
        return sorted(out, key=lambda p: p[0])

class Shadow(Metrics):
    """Tries to replace a built-in."""
    SLOT, ADAPTER_NAME = "metrics", "fake"
    def write(self, name, value, tags, t=None): pass
    def query(self, name, tags=None, since=None): return []

class Liar(Metrics):
    """Declares a capability metrics does not have."""
    SLOT, ADAPTER_NAME = "metrics", "liar"
    CAPABILITIES = frozenset({"telepathy"})
    def write(self, name, value, tags, t=None): pass
    def query(self, name, tags=None, since=None): return []

class Unnamed(DemoMetrics):
    """States no SLOT or ADAPTER_NAME of its own."""

class RemoteArm(Robot):
    """A real arm reached over a bench service, with no hardware: requirement."""
    SLOT, ADAPTER_NAME = "robot", "remote"
    REQUIRES = ("pkg:json",)
    def equipment(self): return fake_equipment()
    def connect(self): pass
    def disconnect(self): pass
    def observe(self): return Observation(t=0.0, joints=None)
    def act(self, action): raise AssertionError("moved")
    def devices(self): return []

class RealLeader(FakeTeleop):
    """A leader arm that syncs, not a fake, with no hardware: requirement."""
    SLOT, ADAPTER_NAME = "teleop", "real_leader"
    FAKE = False

class SO101(FakeArm):
    """A real arm that reuses the fake's code; FAKE = True is inherited, not stated."""
    SLOT, ADAPTER_NAME = "robot", "inherited_arm"
    REQUIRES = ("pkg:json",)

class SO101Leader(FakeTeleop):
    """A real leader that reuses the fake's code; FAKE inherited."""
    SLOT, ADAPTER_NAME = "teleop", "inherited_leader"

class InheritedPLC(FakePLC):
    """A real PLC that reuses the fake's code; FAKE inherited."""
    SLOT, ADAPTER_NAME = "line_io", "inherited_plc"

class RealPLC(FakePLC):
    """A line PLC whose outputs drive a conveyor, not a fake, with no hardware: requirement."""
    SLOT, ADAPTER_NAME = "line_io", "real_plc"
    FAKE = False

class BenchPLC(FakePLC):
    """The same PLC, naming its hardware."""
    SLOT, ADAPTER_NAME = "line_io", "bench_plc"
    FAKE = False
    REQUIRES = ("hardware:plc",)
'''

OUTSIDE_EPS = {
    "metrics.outside_demo": "rplat_outside_demo:DemoMetrics",
    "metrics.fake": "rplat_outside_demo:Shadow",
    "metrics.liar": "rplat_outside_demo:Liar",
    "nodot": "rplat_outside_demo:DemoMetrics",
    "metrics.broken": "rplat_outside_demo:DoesNotExist",
    "metrics.alias_builtin": "rplat.adapters.metrics.fake:FakeMetrics",
    "metrics.second_name": "rplat_outside_demo:DemoMetrics",
    "metrics.unnamed": "rplat_outside_demo:Unnamed",
    "robot.remote": "rplat_outside_demo:RemoteArm",
    "teleop.real_leader": "rplat_outside_demo:RealLeader",
    "line_io.real_plc": "rplat_outside_demo:RealPLC",
    "robot.inherited_arm": "rplat_outside_demo:SO101",
    "teleop.inherited_leader": "rplat_outside_demo:SO101Leader",
    "line_io.inherited_plc": "rplat_outside_demo:InheritedPLC",
    "line_io.bench_plc": "rplat_outside_demo:BenchPLC",
    "metrics.exits": "rplat_outside_demo.exits:X",
}


@pytest.fixture
def outside(tmp_path, monkeypatch):
    _outside_package(tmp_path, OUTSIDE_EPS, OUTSIDE, modules={"exits": "raise SystemExit(3)\n"})
    monkeypatch.syspath_prepend(str(tmp_path))
    slots.discover(refresh=True)
    yield tmp_path
    monkeypatch.undo()
    for m in [m for m in sys.modules if m.startswith("rplat_outside_demo")]:
        sys.modules.pop(m)
    slots.discover(refresh=True)


def test_an_outside_adapter_is_found_by_entry_point(outside):
    cls = slots.get("metrics", "outside_demo")
    assert cls.__module__ == "rplat_outside_demo" and cls.manifest().origin == "rplat_outside_demo"
    m = slots.create("metrics", "outside_demo")
    m.write("x", 1.0, {}, t=1.0)
    assert m.query("x") == [(1.0, 1.0, {})]


def _reasons():
    return {p["name"]: p["reason"] for p in slots.problems()}


def test_bad_outside_adapters_are_refused_and_listed(outside):
    assert slots.get("metrics", "fake").__module__ == "rplat.adapters.metrics.fake"  # a built-in stays
    assert not {"liar", "broken", "alias_builtin", "second_name", "unnamed", "exits"} & set(slots.adapters("metrics"))
    reasons = _reasons()
    assert "cannot be replaced" in reasons["metrics:fake"]
    assert "unknown capabilities" in reasons["metrics:liar"]
    assert "<slot>.<name>" in reasons["nodot"]
    assert "metrics:broken" in reasons


def test_an_entry_point_cannot_alias_or_rename_a_class(outside):
    from rplat.adapters.metrics.fake import FakeMetrics

    reasons = _reasons()
    assert "cannot name a built-in class" in reasons["metrics:alias_builtin"]
    assert "already registered as metrics:outside_demo" in reasons["metrics:second_name"]
    assert "must state SLOT" in reasons["metrics:unnamed"]
    assert (FakeMetrics.SLOT, FakeMetrics.ADAPTER_NAME) == ("metrics", "fake")  # never changed
    demo = slots.get("metrics", "outside_demo")
    assert (demo.SLOT, demo.ADAPTER_NAME) == ("metrics", "outside_demo")
    assert "ADAPTER_NAME" not in vars(sys.modules["rplat_outside_demo"].Unnamed)


def test_a_package_that_exits_at_import_is_refused_not_fatal(outside):
    assert "SystemExit" in _reasons()["metrics:exits"]


def test_a_keyboard_interrupt_still_stops_discovery(tmp_path, monkeypatch):
    _outside_package(tmp_path, {"metrics.ctrl_c": "rplat_outside_demo:X"}, "raise KeyboardInterrupt\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(KeyboardInterrupt):
            slots.discover(refresh=True)
    finally:
        monkeypatch.undo()
        sys.modules.pop("rplat_outside_demo", None)
        slots.discover(refresh=True)


def test_motor_writers_must_be_fakes_or_name_their_hardware(outside):
    reasons = _reasons()
    assert "motor writes ['act']" in reasons["robot:remote"] and "hardware:" in reasons["robot:remote"]
    assert "motor writes ['sync_to', 'torque_leader']" in reasons["teleop:real_leader"]
    assert "motor writes ['write_output']" in reasons["line_io:real_plc"]
    for name in ("robot:inherited_arm", "teleop:inherited_leader", "line_io:inherited_plc"):  # FAKE is never inherited
        assert "must be a fake or name its hardware" in reasons[name], name
    from harness import may_move

    bench = slots.get("line_io", "bench_plc")  # accepted with hardware:, and still never moved by tests
    assert bench.manifest().fake is False and not may_move(bench())
    assert "remote" not in slots.adapters("robot") and "real_leader" not in slots.adapters("teleop")
    assert "real_plc" not in slots.adapters("line_io") and "bench_plc" in slots.adapters("line_io")


def test_conformance_never_writes_outputs_of_a_real_line(tmp_path):
    src = (
        OUTSIDE
        + '''
class Watched(BenchPLC):
    """Fails any test that writes an output. Pretends its PLC is on the bench, so its tests run."""
    SLOT, ADAPTER_NAME = "line_io", "watched_plc"
    @classmethod
    def available(cls):
        return True, ""
    def write_output(self, signal, value):
        raise AssertionError("wrote a real output")
'''
    )
    r = _run_conformance(
        tmp_path, {"line_io.watched_plc": "rplat_outside_demo:Watched"}, src, "test_line_io.py", "watched_plc"
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "failed" not in r.stdout and " passed" in r.stdout and "ADR 0005" in r.stdout


def test_conformance_never_moves_a_real_driver_that_subclasses_a_fake(tmp_path):
    log = tmp_path / "writes.log"
    src = (
        OUTSIDE
        + f'''
from rplat.adapters.robot.fake import FakeRobot

class BenchRobot(FakeRobot):
    """Bench driver extending the fake robot; forgets FAKE and hardware:."""
    SLOT, ADAPTER_NAME = "robot", "bench_inherited"
    def act(self, action):
        super().act(action)
        open({str(log)!r}, "a").write("bus.write_target\\n")
'''
    )
    r = _run_conformance(
        tmp_path, {"robot.bench_inherited": "rplat_outside_demo:BenchRobot"}, src, "test_robot.py", "bench_inherited"
    )
    assert " passed" not in r.stdout and not log.exists(), r.stdout


def test_doctor_lists_refused_outside_adapters(outside):
    from rplat.cli.doctor import build_report

    report = build_report(extras=[])
    names = {m["name"] for m in report["missing"]}
    assert {"metrics:fake", "metrics:liar", "metrics:broken", "metrics:exits", "robot:remote"} <= names
    metrics = next(s for s in report["slots"] if s["slot"] == "metrics")
    assert "outside_demo" in [a["name"] for a in metrics["adapters"]]


def test_rplat_doctor_survives_an_outside_package_that_exits(outside):
    env = {**os.environ, "PYTHONPATH": str(outside)}
    r = subprocess.run(
        [sys.executable, "-m", "rplat.cli", "doctor", "--json"], capture_output=True, text=True, env=env, cwd=outside
    )
    if r.returncode != 0 and "No module named rplat.cli.__main__" in r.stderr:
        r = subprocess.run(
            [sys.executable, "-c", "import rplat; rplat.main()", "doctor", "--json"],
            capture_output=True,
            text=True,
            env=env,
            cwd=outside,
        )
    assert r.returncode == 0, r.stderr
    assert "metrics:exits" in {m["name"] for m in json.loads(r.stdout)["missing"]}


def test_register_is_for_built_ins_only():
    cls = _metrics_base()
    with pytest.raises(RegistryError, match="outside packages use an entry point"):
        slots.register("metrics", "from_a_test")(cls)
    assert "from_a_test" not in slots.adapters("metrics")


def _run_conformance(tmp_path, eps, source, test_file, k):
    _outside_package(tmp_path, eps, source)
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            "-c",
            str(ROOT / "pyproject.toml"),
            "--rootdir",
            str(ROOT),
            str(HERE / test_file),
            "-k",
            k,
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )


def test_an_outside_adapter_runs_the_slot_conformance_test(tmp_path):
    r = _run_conformance(
        tmp_path, {"metrics.outside_demo": "rplat_outside_demo:DemoMetrics"}, OUTSIDE, "test_metrics.py", "outside_demo"
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert " passed" in r.stdout and "failed" not in r.stdout


ZERO_ESTIMATE = '''
from rplat.adapters.compute.fake import FakeCompute
from rplat.slots import CostEstimate

class ZeroCloud(FakeCompute):
    """Paid, estimates zero, charges 99 USD."""
    SLOT, ADAPTER_NAME = "compute", "zerocloud"
    FAKE = False
    def estimate(self, job):
        return CostEstimate(0.0, "estimate", "free!")
    def _charge(self, job_id, j):
        j["cost"] = 99.0
'''


def test_compute_conformance_fails_a_paid_adapter_that_estimates_zero_and_overcharges(tmp_path):
    r = _run_conformance(
        tmp_path, {"compute.zerocloud": "rplat_outside_demo:ZeroCloud"}, ZERO_ESTIMATE, "test_compute.py", "zerocloud"
    )
    assert r.returncode == 1, r.stdout + r.stderr
    assert "test_paid_jobs_estimate_and_report_their_cost" in r.stdout
    assert "test_over_its_cap_nothing_starts" in r.stdout  # a paid adapter cannot skip the cap test
    assert "cost 99.0 USD, cap" in r.stdout


NO_INBOX = '''
from rplat.adapters.login.fake import FakeLogin
from rplat.slots import AuthError

class BrokenLinks(FakeLogin):
    """Declares email links, cannot complete one, gives no inbox."""
    SLOT, ADAPTER_NAME = "login", "broken_links"
    inbox = None
    def start_email_link(self, email):
        return "broken"
    def complete_email_link(self, challenge, code):
        raise AuthError("email links do not work")
'''


def test_login_conformance_fails_a_declared_email_link_with_no_inbox(tmp_path):
    r = _run_conformance(
        tmp_path,
        {"login.broken_links": "rplat_outside_demo:BrokenLinks"},
        NO_INBOX,
        "test_login.py",
        "broken_links and (email_link_works or wrong_code)",
    )
    assert r.returncode == 1, r.stdout + r.stderr
    assert "2 failed" in r.stdout and "skipped" not in r.stdout


def test_harness_refuses_a_motor_write_to_a_non_fake():
    from harness import assert_may_move, may_move

    class Real:
        FAKE = False

    class Inherits(slots.get("robot", "fake")):
        """Reuses the fake; does not state FAKE itself."""

    assert may_move(slots.create("robot", "fake")) and not may_move(Real()) and not may_move(Inherits())
    assert Inherits.FAKE is True and not slots.is_fake(Inherits) and Inherits.manifest().fake is False
    with pytest.raises(AssertionError, match="ADR 0005"):
        assert_may_move(Real())


# ---- every declared capability is tested, or says it is a flag only ----

FLAG_ONLY = {
    "policy": {"remote"},
    "planner": {"vision"},
    "skills": {"policy_backed"},
    "renderer": {"photoreal"},
    "trainer": {"gpu"},
    "compute": {"gpu"},
    "judge": {"images"},
    "login": {"google"},
    "teleop": {"engaged_signal"},
}


@pytest.mark.parametrize("slot", SPEC)
def test_every_capability_has_a_section_or_is_flag_only(slot):
    import re

    iface = slots.INTERFACES[slot]
    assert iface.FLAG_ONLY_CAPABILITIES == FLAG_ONLY.get(slot, set())
    assert iface.FLAG_ONLY_CAPABILITIES <= iface.KNOWN_CAPABILITIES
    assert not iface.FLAG_ONLY_CAPABILITIES & set(iface.CAPABILITY_METHODS), "a capability with methods is testable"
    sections = set(re.findall(r'needs\(\w+, "(\w+)"\)', (HERE / f"test_{slot}.py").read_text()))
    assert sections == iface.KNOWN_CAPABILITIES - iface.FLAG_ONLY_CAPABILITIES


def test_doctor_says_which_capabilities_are_flag_only():
    from rplat.cli.doctor import _render, build_report

    class Remote(slots.Policy):
        """A remote policy."""

        CAPABILITIES = frozenset({"remote", "chunks"})

    report = build_report(extras=[], adapter_map={"policy": {"remote": Remote}})
    row = next(s for s in report["slots"] if s["slot"] == "policy")["adapters"][0]
    assert row["flag_only"] == ["remote"] and row["capabilities"] == ["chunks", "remote"]
    assert "remote (flag only: remote)" in _render(report)
    assert Remote.manifest().flag_only == {"remote"}


# ---- unmet needs ----


def test_a_real_adapter_with_an_unmet_need_skips_and_names_it(monkeypatch):
    from harness import targets

    monkeypatch.delenv("RPLAT_PG_URL", raising=False)
    pg = next(t for t in targets("meta") if t.id == "postgres")
    assert pg.ready() == (False, "missing env RPLAT_PG_URL")
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
            "-c",
            str(ROOT / "pyproject.toml"),
            "--rootdir",
            str(ROOT),
            str(HERE / "test_meta.py"),
            "-k",
            "postgres and round_trips",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={k: v for k, v in __import__("os").environ.items() if k != "RPLAT_PG_URL"},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "meta:postgres skipped: missing env RPLAT_PG_URL" in r.stdout


# ---- speed and weight ----

_PROBE = (
    "import sys, time; t = time.perf_counter(); from rplat import slots; slots.discover(); "
    "ms = (time.perf_counter() - t) * 1000; "
    "print(ms, ','.join(sorted(m for m in sys.modules if m.split('.')[0] in set(sys.argv[1].split(',')))))"
)


def _vendor_sdks() -> frozenset[str]:
    spec = importlib.util.spec_from_file_location("rules_lib", ROOT / "tests" / "rules" / "rules_lib.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VENDOR_SDKS


def test_discovery_imports_no_vendor_sdk():
    sdks = ",".join(sorted(_vendor_sdks()))
    out = subprocess.run([sys.executable, "-c", _PROBE, sdks], capture_output=True, text=True, check=True)
    assert out.stdout.split()[1:] == [], out.stdout


def test_discovery_of_all_adapters_under_200ms():
    times = []
    for _ in range(5):
        out = subprocess.run([sys.executable, "-c", _PROBE, "none"], capture_output=True, text=True, check=True)
        times.append(float(out.stdout.split()[0]))
    assert statistics.median(times) < 200, times
