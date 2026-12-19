"""What a user sees from the `rplat` command: help, version, doctor, --json, discovery, startup cost."""

import json
import re
import subprocess
import sys
from importlib import metadata

import jsonschema
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.cli.doctor import REPORT_SCHEMA, Extra, build_report

runner = CliRunner()


def run(*args):
    return runner.invoke(build_app(), list(args))


def test_help_exits_zero_and_lists_doctor():
    r = run("--help")
    assert r.exit_code == 0
    # CI sets GITHUB_ACTIONS, which makes typer emit color codes inside option names
    out = re.sub(r"\x1b\[[0-9;]*m", "", r.output)
    assert "doctor" in out
    assert "--version" in out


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
        Extra(
            name="ghost",
            module="rplat_no_such_module_xyz",
            install="uv pip install ghost",
            blocks=["policy:ghost-policy", "trainer:ghost-trainer"],
        ),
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

    monkeypatch.setattr(
        d,
        "EXTRAS",
        [
            Extra(
                name="ghost",
                module="rplat_no_such_module_xyz",
                install="uv pip install ghost",
                blocks=["policy:ghost-policy"],
            )
        ],
    )
    r = run("doctor")
    assert r.exit_code == 0
    assert "ghost" in r.output and "policy:ghost-policy" in r.output


def test_doctor_reports_adapter_availability():
    from rplat import slots

    class Needy(slots.Adapter):
        REQUIRES = ["env:RPLAT_TEST_NEVER_SET"]

    report = build_report(extras=[], adapter_map={"robot": {"needy": Needy}})
    robot = next(s for s in report["slots"] if s["slot"] == "robot")
    assert robot["adapters"] == [
        {
            "name": "needy",
            "available": False,
            "reason": "missing env RPLAT_TEST_NEVER_SET",
            "fake": False,
            "capabilities": [],
            "flag_only": [],
        }
    ]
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


def _leaf_commands_without_json(cmd, path=""):
    """Names of leaf commands that lack --json, walking into groups."""
    subs = getattr(cmd, "commands", None)
    if subs:
        out = []
        for name, sub in subs.items():
            out += _leaf_commands_without_json(sub, f"{path} {name}".strip())
        return out
    opts = {o for p in cmd.params for o in getattr(p, "opts", [])}
    return [] if "--json" in opts else [path]


def _app_with(tmp_path, monkeypatch, source):
    import rplat.cli as cli

    sys.modules.pop("rplat.cli.extra", None)
    (tmp_path / "extra.py").write_text(source)
    monkeypatch.setattr(cli, "__path__", [*cli.__path__, str(tmp_path)])
    import typer.main

    return typer.main.get_command(cli.build_app())


def test_every_command_takes_json():
    import typer.main

    assert _leaf_commands_without_json(typer.main.get_command(build_app())) == []


GROUP_ALL_JSON = (
    "import typer\n"
    "def register(app):\n"
    "    g = typer.Typer()\n"
    "    @g.command('a')\n"
    "    def a(j: bool = typer.Option(False, '--json')): pass\n"
    "    @g.command('b')\n"
    "    def b(j: bool = typer.Option(False, '--json')): pass\n"
    "    app.add_typer(g, name='grp')\n"
)
GROUP_ONE_MISSING = GROUP_ALL_JSON.replace("def b(j: bool = typer.Option(False, '--json')): pass", "def b(): pass")
GROUP_CALLBACK_ONLY = (
    "import typer\n"
    "def register(app):\n"
    "    g = typer.Typer()\n"
    "    @g.callback()\n"
    "    def cb(j: bool = typer.Option(False, '--json')): pass\n"
    "    @g.command('b')\n"
    "    def b(): pass\n"
    "    app.add_typer(g, name='grp')\n"
)


def test_json_check_passes_group_whose_leaves_all_take_json(tmp_path, monkeypatch):
    assert _leaf_commands_without_json(_app_with(tmp_path, monkeypatch, GROUP_ALL_JSON)) == []


def test_json_check_flags_leaf_missing_json_in_group(tmp_path, monkeypatch):
    assert _leaf_commands_without_json(_app_with(tmp_path, monkeypatch, GROUP_ONE_MISSING)) == ["grp b"]
    assert _leaf_commands_without_json(_app_with(tmp_path, monkeypatch, GROUP_CALLBACK_ONLY)) == ["grp b"]


def test_root_json_before_command_gives_json():
    r = run("--json", "doctor")
    assert r.exit_code == 0
    jsonschema.validate(json.loads(r.output), REPORT_SCHEMA)


def test_root_json_alone_is_not_silent_success():
    r = run("--json")
    assert r.exit_code != 0 or r.output.strip()


def test_missing_adapter_says_what_it_blocks_in_user_terms():
    from rplat import slots

    class S3(slots.Adapter):
        REQUIRES = ["env:RPLAT_TEST_NEVER_SET"]

    report = build_report(extras=[], adapter_map={"blob": {"s3": S3}})
    m = next(m for m in report["missing"] if m["name"] == "blob:s3")
    assert m["blocks"] == ["cloud file storage and sync"]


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
    import os

    slack = 2.0 if os.environ.get("CI") else 1.0  # shared CI runners are slower and noisier than a laptop
    subprocess.run([exe, "--help"], capture_output=True, check=True)  # warm up: first run reads cold files
    times = []
    for _ in range(15):
        t = time.perf_counter()
        subprocess.run([exe, "--help"], capture_output=True, check=True)
        times.append((time.perf_counter() - t) * 1000)
    assert statistics.median(times) < 500 * slack, times


def test_every_adapter_with_requirements_says_what_it_blocks():
    from rplat import slots
    from rplat.cli.doctor import ADAPTER_BLOCKS

    missing = [
        f"{slot}:{name}"
        for slot in slots.SLOTS
        for name, cls in slots.adapters(slot).items()
        if cls.REQUIRES and not cls.BLOCKS and f"{slot}:{name}" not in ADAPTER_BLOCKS
    ]
    assert missing == [], f"set BLOCKS on these adapters: {missing}"


def test_manifest_blocks_win_over_the_shared_table():
    from rplat import slots

    class Own(slots.Adapter):
        REQUIRES = ["env:RPLAT_TEST_NEVER_SET"]
        BLOCKS = "its own words"

    report = build_report(extras=[], adapter_map={"blob": {"s3": Own}})
    assert next(m for m in report["missing"] if m["name"] == "blob:s3")["blocks"] == ["its own words"]


def test_doctor_json_lists_all_18_slots_each_with_a_fake():
    r = run("doctor", "--json")
    report = json.loads(r.output)
    assert len(report["slots"]) == 18
    for s in report["slots"]:
        assert any(a["fake"] and a["available"] for a in s["adapters"]), s["slot"]


def test_doctor_names_a_real_adapter_with_an_unmet_need(monkeypatch):
    monkeypatch.delenv("RPLAT_S3_BUCKET", raising=False)
    report = build_report(extras=[])
    blob = next(s for s in report["slots"] if s["slot"] == "blob")
    s3 = next(a for a in blob["adapters"] if a["name"] == "s3")
    assert s3 == {
        "name": "s3",
        "available": False,
        "reason": "missing env RPLAT_S3_BUCKET",
        "fake": False,
        "flag_only": [],
        "capabilities": [],
    }
    m = next(m for m in report["missing"] if m["name"] == "blob:s3")
    assert m["blocks"] == ["cloud file storage and sync"]
