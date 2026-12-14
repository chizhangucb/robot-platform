"""The registry: discovery, outside packages, honest manifests, a fake and a conformance test per slot, speed."""
import importlib.util
import json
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
    "robot", "sensors", "teleop", "policy", "planner", "skills", "simulator", "renderer", "data_source",
    "pipeline_step", "trainer", "compute", "judge", "blob", "meta", "metrics", "line_io", "login",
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
        def write(self, name, value, tags, t=None): pass
        def query(self, name, tags=None, since=None): return []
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
        def path(self, key): return "/tmp/x"
    with pytest.raises(RegistryError, match="does not declare 'local_path'"):
        slots.register("blob", "hides")(Hides)


def test_a_robot_must_state_its_equipment():
    class NoProfile(slots.Robot):
        """No equipment profile."""
        def connect(self): pass
        def disconnect(self): pass
        def observe(self): pass
        def act(self, action): pass
        def devices(self): return []
    with pytest.raises(RegistryError, match="equipment"):
        slots.register("robot", "no_profile")(NoProfile)


def test_abstract_methods_and_bad_requirements_are_refused():
    class Half(slots.Metrics):
        """Half done."""
        def write(self, name, value, tags, t=None): pass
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


def test_undeclared_capability_calls_name_the_adapter():
    with pytest.raises(Unsupported, match="blob:fake does not declare capability 'local_path'"):
        slots.create("blob", "fake").path("k")


# ---- outside packages, by entry point ----


def _outside_package(root: Path, eps: dict[str, str], source: str) -> None:
    pkg = root / "rplat_outside_demo"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(textwrap.dedent(source))
    info = root / "rplat_outside_demo-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: rplat-outside-demo\nVersion: 0.1\n")
    lines = "\n".join(f"{k} = {v}" for k, v in eps.items())
    (info / "entry_points.txt").write_text(f"[rplat.adapters]\n{lines}\n")


OUTSIDE = '''
from rplat.slots import Metrics

class DemoMetrics(Metrics):
    """Metrics from an outside package."""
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
    def write(self, name, value, tags, t=None): pass
    def query(self, name, tags=None, since=None): return []

class Liar(Metrics):
    """Declares a capability metrics does not have."""
    CAPABILITIES = frozenset({"telepathy"})
    def write(self, name, value, tags, t=None): pass
    def query(self, name, tags=None, since=None): return []
'''


@pytest.fixture
def outside(tmp_path, monkeypatch):
    _outside_package(tmp_path, {
        "metrics.outside_demo": "rplat_outside_demo:DemoMetrics",
        "metrics.fake": "rplat_outside_demo:Shadow",
        "metrics.liar": "rplat_outside_demo:Liar",
        "nodot": "rplat_outside_demo:DemoMetrics",
        "metrics.broken": "rplat_outside_demo:DoesNotExist",
    }, OUTSIDE)
    monkeypatch.syspath_prepend(str(tmp_path))
    slots.discover(refresh=True)
    yield tmp_path
    monkeypatch.undo()
    sys.modules.pop("rplat_outside_demo", None)
    slots.discover(refresh=True)


def test_an_outside_adapter_is_found_by_entry_point(outside):
    cls = slots.get("metrics", "outside_demo")
    assert cls.__module__ == "rplat_outside_demo" and cls.manifest().origin == "rplat_outside_demo"
    m = slots.create("metrics", "outside_demo")
    m.write("x", 1.0, {}, t=1.0)
    assert m.query("x") == [(1.0, 1.0, {})]


def test_bad_outside_adapters_are_refused_and_listed(outside):
    assert slots.get("metrics", "fake").__module__ == "rplat.adapters.metrics.fake"  # a built-in stays
    assert "liar" not in slots.adapters("metrics") and "broken" not in slots.adapters("metrics")
    reasons = {p["name"]: p["reason"] for p in slots.problems()}
    assert "cannot be replaced" in reasons["metrics:fake"]
    assert "unknown capabilities" in reasons["metrics:liar"]
    assert "<slot>.<name>" in reasons["nodot"]
    assert "metrics:broken" in reasons


def test_doctor_lists_refused_outside_adapters(outside):
    from rplat.cli.doctor import build_report

    report = build_report(extras=[])
    names = {m["name"] for m in report["missing"]}
    assert {"metrics:fake", "metrics:liar", "metrics:broken"} <= names
    metrics = next(s for s in report["slots"] if s["slot"] == "metrics")
    assert "outside_demo" in [a["name"] for a in metrics["adapters"]]


def test_an_outside_adapter_runs_the_slot_conformance_test(tmp_path):
    _outside_package(tmp_path, {"metrics.outside_demo": "rplat_outside_demo:DemoMetrics"}, OUTSIDE)
    env = {**__import__("os").environ, "PYTHONPATH": str(tmp_path)}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c",
                        str(ROOT / "pyproject.toml"), "--rootdir", str(ROOT),
                        str(HERE / "test_metrics.py"), "-k", "outside_demo"],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert " passed" in r.stdout and "failed" not in r.stdout


# ---- unmet needs ----


def test_a_real_adapter_with_an_unmet_need_skips_and_names_it(monkeypatch):
    from harness import targets

    monkeypatch.delenv("RPLAT_PG_URL", raising=False)
    pg = next(t for t in targets("meta") if t.id == "postgres")
    assert pg.ready() == (False, "missing env RPLAT_PG_URL")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "-c",
                        str(ROOT / "pyproject.toml"), "--rootdir", str(ROOT),
                        str(HERE / "test_meta.py"), "-k", "postgres and round_trips"],
                       capture_output=True, text=True, cwd=ROOT,
                       env={k: v for k, v in __import__("os").environ.items() if k != "RPLAT_PG_URL"})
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
