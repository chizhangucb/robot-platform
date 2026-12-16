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


@pytest.mark.parametrize("text,needle", [
    ("bogus: 1\n", "bogus"),
    ("meta: {adapter: sqlite}\nmeta: {adapter: sqlite}\n", "duplicate key 'meta'"),
])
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
    assert code == 2 and "True" not in out.err and "true: 1" in out.err
