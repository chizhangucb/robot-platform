"""A broken settings file is one plain line and exit 2, never a traceback; messages name keys as the file wrote them."""

import pytest
import yaml

from rplat import yamlfile
from rplat.cli import main


def _run(monkeypatch, tmp_path, capsys, yaml_text, *argv):
    (tmp_path / "rplat.yaml").write_text(yaml_text)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("sys.argv", ["rplat", *argv])
    with pytest.raises(SystemExit) as ex:
        main()
    return ex.value.code, capsys.readouterr()


@pytest.mark.parametrize(
    "text,needle",
    [
        ("bogus: 1\n", "bogus"),
        ("meta: {adapter: sqlite}\nmeta: {adapter: sqlite}\n", "duplicate key 'meta'"),
    ],
)
def test_broken_settings_file_is_one_line_exit_2(monkeypatch, tmp_path, capsys, text, needle):
    code, out = _run(monkeypatch, tmp_path, capsys, text, "ledger")
    assert code == 2
    assert "Traceback" not in out.err and "Traceback" not in out.out
    assert needle in out.err
    assert len(out.err.strip().splitlines()) == 1
    assert "rplat.yaml" in out.err


def test_true_key_is_not_named_x_dot_True():
    with pytest.raises(yamlfile.DuplicateKey) as ex:
        yamlfile.load("x:\n  yes: 1\n  true: 2\n")
    assert "x.true" in str(ex.value) and "x.True" not in str(ex.value)


def test_unknown_true_key_in_settings_named_as_yaml(monkeypatch, tmp_path, capsys):
    code, out = _run(monkeypatch, tmp_path, capsys, "on: 1\n", "ledger")
    assert code == 2 and "'true'" in out.err and "True" not in out.err


def test_nan_key_repeated_through_alias_is_refused():
    with pytest.raises(yaml.YAMLError):
        yamlfile.load("? &k !!float nan\n: first\n? *k\n: second\n")


def test_revise_error_names_path_once(tmp_path, capsys, monkeypatch):
    from typer.testing import CliRunner
    from rplat.cli import build_app

    r = CliRunner().invoke(build_app(), ["data", "revise", "--recipe", str(tmp_path / "missing.yaml")])
    assert r.exit_code == 2
    assert r.output.count(str(tmp_path / "missing.yaml")) == 1


def test_revise_recipe_with_true_and_unknown_keys_exits_2_without_traceback(tmp_path):
    from typer.testing import CliRunner
    from rplat.cli import build_app

    f = tmp_path / "r.yaml"
    f.write_text("name: n\ntask: t\nsessions: []\non: 1\nbogus: 2\n")
    r = CliRunner().invoke(build_app(), ["data", "revise", "--recipe", str(f)])
    assert r.exit_code == 2 and "Traceback" not in r.output and "'true'" in r.output


def test_revise_path_not_dropped_when_it_is_a_substring_of_the_message(tmp_path):
    from typer.testing import CliRunner
    from rplat.cli import build_app

    f = tmp_path / "r.yaml"
    f.write_text("name: n\ntask: t\nsessions: []\nr.yaml: 1\n")
    r = CliRunner().invoke(build_app(), ["data", "revise", "--recipe", str(f)])
    assert r.output.startswith(f"{f}: ") and r.output.count(str(f)) == 1


def test_bad_quota_names_keys_as_yaml(monkeypatch, tmp_path, capsys):
    code, out = _run(monkeypatch, tmp_path, capsys, "quota: {on: 1}\n", "ledger")
    assert code == 2 and "True" not in out.err and "unknown keys ['true']" in out.err


# ---- round 1: a refusal names the file, the key and what is wrong, never a value from the file (Codex N1)

S = "REVIEW_SECRET_SENTINEL"


@pytest.mark.parametrize(
    "text",
    [
        f"meta: {{config: {{password: {S}}}}}\n",  # nested secret under a slot with no adapter
        f"meta: {{adapter: sqlite, config: [{S}]}}\n",  # slot config as a list
        f"meta: [{S}]\n",  # list item
        f"meta: [{S}\n",  # YAML syntax error inside a value
        f"meta: {{adapter: sqlite, config: {{password: {S}}}}}\nmeta: {{adapter: sqlite}}\n",  # duplicate key
        f"bogus: {S}\n",  # unknown key
        f"quota: {{cap_bytes: 1, bogus: {S}}}\n",  # unknown key under quota
        f"quota: {S}\n",
        f"quota: {{cap_bytes: {S}}}\n",
        f"quota: {{warn_fraction: {S}}}\n",
        f"home: [{S}]\n",
        f"allow_fakes: {S}\n",
        f"meta: {{adapter: [{S}]}}\n",
        f"home: !!int {S}\n",
        f"home: !!bool {S}\n",
        f"home: !!timestamp {S}\n",  # a tag PyYAML cannot build
        f'home: "{S}\\q"\n',  # bad escape in a quoted value
        f"allow_fakes: {S}\nhome: *nope\n",  # undefined alias (an alias name is a name, like a key) after a value
    ],
)
def test_a_refusal_never_echoes_a_value_from_the_settings_file(monkeypatch, tmp_path, capsys, text):
    code, out = _run(monkeypatch, tmp_path, capsys, text, "ledger")
    assert code == 2 and "Traceback" not in out.err
    assert "rplat.yaml" in out.err and len(out.err.strip().splitlines()) == 1
    assert S not in out.err and S not in out.out, out.err


def test_an_unregistered_adapter_name_is_not_echoed(monkeypatch, tmp_path, capsys):
    code, out = _run(monkeypatch, tmp_path, capsys, f"meta: {{adapter: {S}}}\n", "ledger")
    assert code == 2 and "meta: no adapter by the configured name" in out.err and S not in out.err + out.out


def test_a_yaml_syntax_error_names_line_and_column_not_the_text(monkeypatch, tmp_path, capsys):
    code, out = _run(monkeypatch, tmp_path, capsys, f"meta: [{S}\n", "ledger")
    assert code == 2 and "line 1, column 7" in out.err and "<unicode string>" not in out.err and "^" not in out.err


def test_a_home_from_the_file_that_cannot_be_created_names_the_file_not_the_path(monkeypatch, tmp_path, capsys):
    (tmp_path / "f").write_text("")
    code, out = _run(monkeypatch, tmp_path, capsys, f"home: {tmp_path}/f/{S}\n", "ledger")
    assert code == 2 and "rplat.yaml: home: cannot create it" in out.err and S not in out.err


def test_a_revision_recipe_refusal_never_echoes_a_value(tmp_path):
    from typer.testing import CliRunner
    from rplat.cli import build_app

    f = tmp_path / "r.yaml"
    for text in (
        f"name: n\ntask: t\nsessions: [a]\nsteps: [{{step: {S}, params: {{sessions: 1}}}}]\n",
        f"name: [{S}\n",
        f"name: !!int {S}\n",
    ):
        f.write_text(text)
        r = CliRunner().invoke(build_app(), ["data", "revise", "--recipe", str(f)])
        assert r.exit_code == 2 and S not in r.output, r.output
    f.write_bytes(b"name: \xff" + S.encode())
    r = CliRunner().invoke(build_app(), ["data", "revise", "--recipe", str(f)])
    assert r.exit_code == 2 and S not in r.output and "not UTF-8 at byte 6" in r.output, r.output
