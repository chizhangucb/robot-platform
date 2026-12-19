"""Config fails closed: unknown names, unknown keys and fakes outside tests are refused, never replaced."""

import pytest

from rplat.config import CHOOSABLE, Config, ConfigError, SlotChoice
from rplat.platform import Platform


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for slot in CHOOSABLE:
        monkeypatch.delenv(f"RPLAT_{slot.upper()}", raising=False)
    monkeypatch.delenv("RPLAT_ALLOW_FAKES", raising=False)
    monkeypatch.chdir(tmp_path)


def test_defaults_build_a_local_platform(tmp_path):
    p = Platform(Config(home=tmp_path))
    assert (
        type(p.meta).__name__ == "SQLiteStore" and type(p.blob._inner).__name__ == "LocalBlobStore"
    )  # behind the storage cap
    assert p.metrics is None
    assert Config(home=tmp_path).choices() == {
        "meta": "sqlite",
        "blob": "local",
        "metrics": None,
        "trainer": None,
        "planner": None,
    }


@pytest.mark.parametrize("slot", CHOOSABLE)
def test_an_unknown_adapter_name_is_refused_for_every_slot(tmp_path, slot):
    cfg = Config(home=tmp_path)
    setattr(cfg, slot, SlotChoice("does_not_exist"))
    with pytest.raises(ConfigError, match=f"{slot}: no adapter by the configured name"):
        Platform(cfg)
    assert slot in cfg.problems()


@pytest.mark.parametrize("slot", ["meta", "blob", "metrics"])
def test_a_fake_is_refused_unless_allowed(tmp_path, slot):
    cfg = Config(home=tmp_path)
    setattr(cfg, slot, SlotChoice("fake"))
    with pytest.raises(ConfigError, match="is a fake"):
        Platform(cfg)
    cfg.allow_fakes = True
    assert type(getattr(Platform(cfg), slot)).__module__ == f"rplat.adapters.{slot}.fake"


def test_allow_fakes_from_env_and_yaml(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_META", "fake")
    assert "meta" in Config.load(create_home=False).problems()
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    assert Config.load(create_home=False).problems() == {}
    monkeypatch.delenv("RPLAT_ALLOW_FAKES")
    (tmp_path / "rplat.yaml").write_text("allow_fakes: true\n")
    assert Config.load(create_home=False).problems() == {}


@pytest.mark.parametrize("value", ['"false"', '"true"', "1", "'no'"])
def test_allow_fakes_must_be_a_real_bool(tmp_path, value):
    (tmp_path / "rplat.yaml").write_text(f"allow_fakes: {value}\nmeta: {{adapter: fake}}\n")
    with pytest.raises(ConfigError, match="allow_fakes must be true or false"):
        Config.load(create_home=False)


def test_an_unset_meta_shows_in_doctor(tmp_path):
    from rplat.cli.doctor import build_report

    (tmp_path / "rplat.yaml").write_text(f"home: {tmp_path / 'h'}\nmeta:\n")
    refused = {m["name"]: m["reason"] for m in build_report(extras=[])["missing"] if m["kind"] == "config"}
    assert "no adapter configured" in refused["config:meta"]


def test_meta_and_blob_cannot_be_turned_off(tmp_path):
    cfg = Config(home=tmp_path, meta=None)
    with pytest.raises(ConfigError, match="meta: no adapter configured"):
        Platform(cfg)


@pytest.mark.parametrize(
    "text,match",
    [
        ("mta: {adapter: sqlite}\n", "unknown keys"),
        ("meta: sqlite\n", "meta must be"),
        ("meta: {adapter: sqlite, extra: 1}\n", "meta must be"),
    ],
)
def test_a_bad_yaml_is_refused(tmp_path, text, match):
    (tmp_path / "rplat.yaml").write_text(text)
    with pytest.raises(ConfigError, match=match):
        Config.load(create_home=False)


def test_load_can_leave_home_alone(tmp_path):
    (tmp_path / "rplat.yaml").write_text(f"home: {tmp_path / 'nothere'}\n")
    Config.load(create_home=False)
    assert not (tmp_path / "nothere").exists()
    Config.load()
    assert (tmp_path / "nothere").is_dir()


def test_doctor_shows_the_configured_adapter_and_refused_choices(tmp_path, monkeypatch):
    from rplat.cli.doctor import _render, build_report

    (tmp_path / "rplat.yaml").write_text(
        f"home: {tmp_path / 'h'}\nmetrics: {{adapter: fake}}\nplanner: {{adapter: nope}}\n"
    )
    report = build_report(extras=[])
    rows = {s["slot"]: s for s in report["slots"]}
    assert rows["meta"]["configured"] == "sqlite" and rows["blob"]["configured"] == "local"
    assert rows["metrics"]["configured"] == "fake" and rows["robot"]["configured"] is None
    refused = {m["name"]: m["reason"] for m in report["missing"] if m["kind"] == "config"}
    assert "is a fake" in refused["config:metrics"] and "no adapter by the configured name" in refused["config:planner"]
    assert "sqlite (configured)" in _render(report)
    assert not (tmp_path / "h").exists()  # doctor looks, it does not create


def test_doctor_reports_an_unreadable_config(tmp_path):
    from rplat.cli.doctor import build_report

    (tmp_path / "rplat.yaml").write_text("bogus: 1\n")
    report = build_report(extras=[])
    assert any(m["kind"] == "config" and "unknown keys" in m["reason"] for m in report["missing"])


@pytest.mark.parametrize(
    "text,match",
    [
        ("meta: [\n", "not valid YAML"),
        ("[bad]\n", "must be a mapping"),
        ("meta: []\n", "meta must be"),
        ("meta: {adapter: sqlite, config: [1]}\n", "meta must be"),
        ("home: 3\n", "home must be a path"),
    ],
)
def test_a_malformed_yaml_is_refused_by_config_and_platform(tmp_path, text, match):
    (tmp_path / "rplat.yaml").write_text(text)
    with pytest.raises(ConfigError, match=match):
        Config.load(create_home=False)
    with pytest.raises(ConfigError, match=match):
        Platform()


def test_doctor_reports_yaml_that_does_not_parse(tmp_path):
    import json
    import subprocess
    import sys

    (tmp_path / "rplat.yaml").write_text(f"home: {tmp_path / 'h'}\nmeta: [\n")
    r = subprocess.run(
        [sys.executable, "-c", "from rplat.cli import main; main()", "doctor", "--json"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    report = json.loads(r.stdout)
    assert len(report["slots"]) == 18
    assert any(m["name"] == "rplat.yaml" and "not valid YAML" in m["reason"] for m in report["missing"])


def test_sync_must_name_a_real_blob_or_meta_adapter(tmp_path):
    from rplat.cli.doctor import build_report

    (tmp_path / "rplat.yaml").write_text(f"home: {tmp_path / 'h'}\nsync: {{adapter: no_such_adapter}}\n")
    assert "no blob or meta adapter by the configured name" in Config.load(create_home=False).problems()["sync"]
    with pytest.raises(ConfigError, match="sync: no blob or meta adapter"):
        Platform()
    assert "config:sync" in {m["name"] for m in build_report(extras=[])["missing"]}
    (tmp_path / "rplat.yaml").write_text(f"home: {tmp_path / 'h'}\nsync: {{adapter: fake}}\n")
    assert "is a fake" in Config.load(create_home=False).problems()["sync"]
    (tmp_path / "rplat.yaml").write_text(f"home: {tmp_path / 'h'}\nsync: {{adapter: s3}}\n")
    assert "sync" not in Config.load(create_home=False).problems()


@pytest.mark.parametrize(
    "name,content",
    [
        ("directory", None),
        ("utf16", "meta: null\n".encode("utf-16")),
        ("bad_utf8", b"meta: \xff\n"),
        ("unknown_home_user", b"home: ~rplat_no_such_user_5821/data\n"),
    ],
)
def test_an_unreadable_yaml_or_home_is_a_config_problem(tmp_path, name, content):
    import json
    import subprocess
    import sys

    p = tmp_path / "rplat.yaml"
    if content is None:
        p.mkdir()
    else:
        p.write_bytes(content)
    with pytest.raises(ConfigError):
        Config.load(create_home=False)
    r = subprocess.run(
        [sys.executable, "-c", "from rplat.cli import main; main()", "doctor", "--json"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    report = json.loads(r.stdout)
    assert len(report["slots"]) == 18 and any(m["name"] == "rplat.yaml" for m in report["missing"])


@pytest.mark.parametrize("value", ["false", "[]", "0", '""', "true", "x"])
def test_a_slot_config_that_is_not_a_mapping_is_refused(tmp_path, value):
    (tmp_path / "rplat.yaml").write_text(f"meta: {{adapter: sqlite, config: {value}}}\n")
    with pytest.raises(ConfigError, match="meta must be"):
        Config.load(create_home=False)


@pytest.mark.parametrize(
    "entry", ["{adapter: sqlite}", "{adapter: sqlite, config: null}", "{adapter: sqlite, config: {}}"]
)
def test_a_missing_or_null_slot_config_means_empty(tmp_path, entry):
    (tmp_path / "rplat.yaml").write_text(f"meta: {entry}\n")
    assert Config.load(create_home=False).meta == SlotChoice("sqlite", {})


def test_a_home_that_cannot_be_created_is_a_config_error(tmp_path):
    (tmp_path / "file").write_text("x")
    (tmp_path / "rplat.yaml").write_text(f"home: {tmp_path / 'file' / 'home'}\n")
    with pytest.raises(ConfigError, match="cannot create it"):
        Config.load()
