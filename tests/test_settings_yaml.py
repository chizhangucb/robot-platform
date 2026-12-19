"""CHI-1024: every YAML settings or config file rplat reads refuses a key stated twice, naming the key and both
lines, instead of keeping the last one. Every file with unique keys loads exactly as ``yaml.safe_load`` reads it."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rplat import yamlfile

ROOT = Path(__file__).resolve().parents[1]
DUP = "a: 1\nb: 2\na: 3\n"  # top-level duplicate: refused before any loader looks at what the keys mean


def _w(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------- the shared loader


@pytest.mark.parametrize(
    "text,path,lines",
    [
        (DUP, "a", (1, 3)),
        ('spend:\n  ask_above: "1.00"\n  ask_above: "500.00"\n', "spend.ask_above", (2, 3)),
        ('spend: {total_cap: "5.00", ask_above: "1.00"}\nspend: {total_cap: "500.00"}\n', "spend", (1, 2)),
        ('spend:\n  total_cap: "5.00"\n  "total_cap": "500.00"\n', "spend.total_cap", (2, 3)),  # quoted is the same key
        ("x:\n  yes: 1\n  true: 2\n", "x.true", (2, 3)),  # both read as true
        ("x:\n  1: a\n  0x1: b\n", "x.1", (2, 3)),  # both read as 1
        ("l:\n  - {k: 1, k: 2}\n", "l.[0].k", (2, 2)),
        ("x: &x {a: 1}\ny: &y {b: 2}\nz:\n  <<: *x\n  <<: *y\n", "z.<<", (4, 5)),  # two merge keys in one mapping
        ("=: 1\n'=': 2\n", "=", (1, 2)),  # a bare = (YAML's value tag) is built as the string '=', like '='
    ],
)
def test_a_key_stated_twice_is_refused_by_path_and_both_lines(text, path, lines):
    with pytest.raises(yamlfile.DuplicateKey) as e:
        yamlfile.load(text)
    assert e.value.path == path and e.value.lines == lines
    assert f"{path!r} at line {lines[0]} and line {lines[1]}" in str(e.value)
    assert isinstance(e.value, yaml.YAMLError)  # every caller's existing YAML refusal catches it


FORMS = [
    "",
    "# only a comment\n",
    "a: 1\n",
    "a: {b: [1, 2, {c: d}]}\n",
    "- 1\n- 2\n",
    "just text\n",
    'spend:\r\n  total_cap: "20.00"\r\n',
    '\ufeffspend:\n  total_cap: "20.00"\n',  # CRLF, byte order mark
    'base: &m "20.00"\nspend:\n  total_cap: *m\n',  # anchor and alias
    'x: &x {total_cap: "500.00", ask_above: "1.00"}\nspend:\n  <<: *x\n  ask_above: "2.00"\n',  # merge, own key wins
    "x: &x {a: 1}\ny: &y {b: 2}\nz:\n  <<: [*x, *y]\n  c: 3\n",  # merge of a list
    "a: 1\nb: 1\n1: a\n'1': b\n",  # 1 and '1' are different keys
    "k: &k [1, 2]\nl: *k\n",
    "a: !!str 017\nb: 017\nc: 0x14\nd: 20:00\ne: .nan\nf: ~\n",
    'a: |\n  20.00\nb: >-\n  x\n  y\nc: "20\\\n  .00"\n',
    # a bare = as a key is YAML's value tag; PyYAML builds it as the string '=' while building the mapping
    "=: 1\n",
    "config: {=: literal}\n",
    "l:\n  - {=: x}\n",
    "x: &x {=: 1}\ny:\n  <<: *x\n  b: 2\n",
    "? &k =\n: 1\nb: *k\n",  # the same node as a key, then as a value: PyYAML reads both as '='
]


@pytest.mark.parametrize("text", FORMS)
def test_unique_keys_load_exactly_as_safe_load_reads_them(text):
    got, want = yamlfile.load(text), yaml.safe_load(text)
    assert repr(got) == repr(want)  # repr: NaN != NaN, and the types must match too


def test_every_yaml_file_in_the_repo_loads_as_before():
    files = [
        p
        for p in ROOT.rglob("*.y*ml")
        if ".venv" not in p.parts and ".tmp" not in p.parts and ".git" not in p.parts and "node_modules" not in p.parts
    ]
    assert files
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert yamlfile.load(text) == yaml.safe_load(text), p


def test_a_self_referencing_alias_still_loads_and_never_hangs():
    got = yamlfile.load("a: &a [*a]\n")
    assert got["a"][0] is got["a"]


@pytest.mark.parametrize(
    "text",
    [
        "a: 1\n---\na: 2\n",
        "a: [1\n",
        "\ta: 1\n",
        "? [1, 2]\n: x\n",
        "a: =\n",  # a bare = as a value: the safe loader has no constructor for it
        "a: &k =\nc: {*k : 1}\n",  # the same, even when that node is used as a key later on
        "o: !!omap [{=: 1}]\n",  # an ordered map builds its keys without PyYAML's mapping rewrite
    ],
)
def test_what_safe_load_refuses_is_still_refused(text):
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(text)
    with pytest.raises(yaml.YAMLError):
        yamlfile.load(text)


def test_line_offset_counts_from_the_start_of_the_file():
    with pytest.raises(yamlfile.DuplicateKey) as e:
        yamlfile.load("license: mit\nlicense: apache-2.0\n", line_offset=1)
    assert e.value.lines == (2, 3)


# ---------------------------------------------------------------- every loader uses it


def _config(tmp_path):
    from rplat.config import Config

    return Config.load(_w(tmp_path, "rplat.yaml", DUP), create_home=False)


def _wiring(tmp_path):
    from rplat.station.discovery import load_wiring

    return load_wiring(_w(tmp_path, "station.yaml", DUP))


def _scene(tmp_path):
    from rplat.twin.scene import Scene

    return Scene.load(_w(tmp_path, "scene.yaml", DUP))


def _randomization(tmp_path):
    from rplat.twin.randomize import Randomization

    return Randomization.load(_w(tmp_path, "randomize.yaml", DUP))


def _revision_recipe(tmp_path):
    from rplat.data.derive import RevisionRecipe

    return RevisionRecipe.load(_w(tmp_path, "revision.yaml", DUP))


def _train_recipe(tmp_path):
    from rplat.improve.checkpoint import TrainRecipe

    return TrainRecipe.load(_w(tmp_path, "train.yaml", DUP))


def _recipe_config(tmp_path):
    from rplat.improve.recipe import RecipeConfig

    return RecipeConfig.load(_w(tmp_path, "recipe.yaml", DUP))


def _improve_settings(tmp_path):
    from rplat.improve.ledger import read_config

    return read_config(_w(tmp_path, "improve.yaml", DUP))


@pytest.mark.parametrize(
    "load,name",
    [
        (_config, "rplat.yaml"),
        (_wiring, "station.yaml"),
        (_scene, "scene.yaml"),
        (_randomization, "randomize.yaml"),
        (_revision_recipe, "revision.yaml"),
        (_train_recipe, "train.yaml"),
        (_recipe_config, "recipe.yaml"),
        (_improve_settings, "improve.yaml"),
    ],
)
def test_every_settings_loader_refuses_a_duplicate_key_naming_the_file(tmp_path, load, name):
    with pytest.raises(ValueError) as e:
        load(tmp_path)
    msg = str(e.value)
    assert "duplicate key 'a' at line 1 and line 3" in msg and name in msg, msg


def test_money_settings_with_a_duplicate_key_refuse_every_paid_job(tmp_path):
    """The ticket's case: ``ask_above: "1.00"`` then ``ask_above: "500.00"`` used to give a 500.00 threshold."""
    from rplat.improve.ledger import SpendPolicy
    from rplat.improve.promote import RegressionRule

    _w(
        tmp_path,
        "improve.yaml",
        'spend:\n  total_cap: "100.00"\n  ask_above: "1.00"\n  ask_above: "500.00"\n'
        "regression: {metric: success_rate, max_drop: 0.1}\n",
    )
    pol = SpendPolicy.load(tmp_path)
    assert pol.ask_above is None and pol.total_cap is None
    assert any("duplicate key 'spend.ask_above' at line 3 and line 4" in p for p in pol.paid_problems())
    rule = RegressionRule.load(tmp_path)
    assert rule.metric is None and any("duplicate key" in p for p in rule.problems)


def test_two_spend_sections_refuse_every_paid_job(tmp_path):
    from rplat.improve.ledger import SpendPolicy

    _w(tmp_path, "improve.yaml", 'spend: {total_cap: "5.00", ask_above: "1.00"}\nspend: {total_cap: "500.00"}\n')
    assert any("duplicate key 'spend' at line 1 and line 2" in p for p in SpendPolicy.load(tmp_path).paid_problems())


def test_a_dataset_card_stating_its_licence_twice_is_unreadable_not_the_last_one():
    from rplat.adapters.data_source.lerobot_import import _front_matter_license

    lic, why = _front_matter_license(b"---\nlicense: cc-by-nc-4.0\nlicense: apache-2.0\n---\n# card\n")
    assert lic is None and "duplicate key 'license' at line 2 and line 3" in why
    assert _front_matter_license(b"---\nlicense: apache-2.0\n---\n") == ("apache-2.0", None)


def test_a_bare_equals_key_reads_as_main_read_it_in_every_kind_of_file(tmp_path):
    """Review round 1: a unique ``=`` key was refused as "not YAML"; main and ``yaml.safe_load`` read it as '='."""
    from rplat.adapters.data_source.lerobot_import import _front_matter_license
    from rplat.config import Config
    from rplat.improve.ledger import SpendPolicy

    assert yamlfile.load("=: 1\n") == {"=": 1}
    assert _front_matter_license(b"---\nlicense: apache-2.0\n=: x\n---\n# card\n") == ("apache-2.0", None)
    assert _front_matter_license(b"---\nlicense: apache-2.0\nconfigs:\n  - {=: x}\n---\n") == ("apache-2.0", None)
    _w(tmp_path, "improve.yaml", 'spend: {total_cap: "20.00", ask_above: "5.00"}\n_notes: {=: x}\n')
    problems = SpendPolicy.load(
        tmp_path
    ).paid_problems()  # refused as main refuses it: by section name, not as bad YAML
    assert len(problems) == 1 and "unknown sections ['_notes']" in problems[0], problems
    blob = Config.load(
        _w(tmp_path, "rplat.yaml", "blob:\n  adapter: local\n  config:\n    =: literal\n"), create_home=False
    ).blob
    assert blob.config == {"=": "literal"}


def test_a_valid_recipe_and_station_config_load_as_before(tmp_path):
    from rplat.improve.checkpoint import TrainRecipe

    bc = ROOT / "tests" / "improve" / "bc.yaml"
    assert TrainRecipe.load(bc).to_dict() == TrainRecipe.from_dict(yaml.safe_load(bc.read_text())).to_dict()
