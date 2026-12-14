"""What a user sees from the `rplat` command: help, version, doctor, --json, discovery, startup cost."""
import json
import subprocess
import sys
from importlib import metadata

import jsonschema
import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.cli.doctor import REPORT_SCHEMA, Extra, build_report

runner = CliRunner()


def run(*args):
    return runner.invoke(build_app(), list(args))


def test_help_exits_zero_and_lists_doctor():
    r = run("--help")
    assert r.exit_code == 0
    assert "doctor" in r.output
    assert "--version" in r.output


def test_version_matches_package_metadata():
    r = run("--version")
    assert r.exit_code == 0
    assert r.output.strip() == metadata.version("rplat")


def test_version_json():
    r = run("--version", "--json")
    assert r.exit_code == 0
    assert json.loads(r.output) == {"version": metadata.version("rplat")}


def test_doctor_text_exits_zero():
    r = run("doctor")
    assert r.exit_code == 0
    assert "robot" in r.output and "meta" in r.output


def test_doctor_json_validates_against_schema():
    r = run("doctor", "--json")
    assert r.exit_code == 0
    report = json.loads(r.output)
    jsonschema.validate(report, REPORT_SCHEMA)
    assert report["version"] == metadata.version("rplat")
    slot_names = [s["slot"] for s in report["slots"]]
    assert "robot" in slot_names and "policy" in slot_names


def test_doctor_names_missing_extra_and_what_it_blocks():
    extras = [
        Extra(name="ghost", module="rplat_no_such_module_xyz", install="uv pip install ghost",
              blocks=["policy:ghost-policy", "trainer:ghost-trainer"]),
        Extra(name="here", module="json", install="", blocks=["nothing"]),
    ]
    report = build_report(extras=extras)
    jsonschema.validate(report, REPORT_SCHEMA)
    by_name = {e["name"]: e for e in report["extras"]}
    assert by_name["ghost"]["installed"] is False
    assert by_name["ghost"]["blocks"] == ["policy:ghost-policy", "trainer:ghost-trainer"]
    assert by_name["here"]["installed"] is True
    missing = [m for m in report["missing"] if m["name"] == "ghost"]
    assert missing and missing[0]["blocks"] == ["policy:ghost-policy", "trainer:ghost-trainer"]
    assert all(m["name"] != "here" for m in report["missing"])


def test_doctor_text_shows_missing_and_blocks(monkeypatch):
    import rplat.cli.doctor as d
    monkeypatch.setattr(d, "EXTRAS", [Extra(name="ghost", module="rplat_no_such_module_xyz",
                                            install="uv pip install ghost", blocks=["policy:ghost-policy"])])
    r = run("doctor")
    assert r.exit_code == 0
    assert "ghost" in r.output and "policy:ghost-policy" in r.output


def test_doctor_reports_adapter_availability():
    from rplat import slots

    class Needy(slots.Adapter):
        REQUIRES = ["env:RPLAT_TEST_NEVER_SET"]

    report = build_report(extras=[], adapter_map={"robot": {"needy": Needy}})
    robot = next(s for s in report["slots"] if s["slot"] == "robot")
    assert robot["adapters"] == [{"name": "needy", "available": False, "reason": "missing env RPLAT_TEST_NEVER_SET"}]
    assert any(m["kind"] == "adapter" and m["name"] == "robot:needy" for m in report["missing"])


def test_command_modules_are_discovered(tmp_path, monkeypatch):
    import rplat.cli as cli
    (tmp_path / "hello.py").write_text(
        "import typer\n"
        "def register(app):\n"
        "    @app.command('hello')\n"
        "    def hello(json_out: bool = typer.Option(False, '--json')):\n"
        "        typer.echo('hi')\n"
    )
    monkeypatch.setattr(cli, "__path__", [*cli.__path__, str(tmp_path)])
    r = runner.invoke(cli.build_app(), ["hello"])
    assert r.exit_code == 0 and r.output.strip() == "hi"


def test_every_command_takes_json():
    app = build_app()
    import typer.main
    root = typer.main.get_command(app)
    for name, cmd in root.commands.items():
        opts = {o for p in cmd.params for o in getattr(p, "opts", [])}
        assert "--json" in opts, f"{name} has no --json"


def test_no_heavy_imports_at_startup():
    code = (
        "import sys; from rplat.cli import build_app; build_app();"
        "bad=[m for m in ('mujoco','numpy','sqlalchemy','pydantic','boto3','torch') if m in sys.modules];"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_entry_point_main_is_importable():
    import rplat
    assert callable(rplat.main)


def test_help_cold_start_median_under_500ms():
    import shutil
    import statistics
    import time
    exe = shutil.which("rplat") or str(__import__("pathlib").Path(sys.executable).parent / "rplat")
    times = []
    for _ in range(10):
        t = time.perf_counter()
        subprocess.run([exe, "--help"], capture_output=True, check=True)
        times.append((time.perf_counter() - t) * 1000)
    assert statistics.median(times) < 500, times
