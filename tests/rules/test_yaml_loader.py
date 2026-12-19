"""Rule (CHI-1024): rplat reads YAML only through ``rplat.yamlfile.load``, which refuses a key stated twice.

PyYAML's own loaders keep the last of two equal keys, so a settings file could override itself silently. No module
under ``src/rplat`` other than ``rplat/yamlfile.py`` may call a PyYAML loader or name one of its Loader classes.
Writing YAML (``safe_dump``) is fine.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "rplat"
ALLOWED = ("yamlfile.py",)
LOADERS = frozenset(
    {
        "load",
        "safe_load",
        "full_load",
        "unsafe_load",
        "load_all",
        "safe_load_all",
        "full_load_all",
        "unsafe_load_all",
        "compose",
        "compose_all",
        "parse",
        "Loader",
        "SafeLoader",
        "FullLoader",
        "UnsafeLoader",
        "BaseLoader",
        "CLoader",
        "CSafeLoader",
        "CFullLoader",
        "CUnsafeLoader",
        "CBaseLoader",
    }
)


def _uses(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id == "yaml"
            and n.attr in LOADERS
        ):
            yield n.lineno, f"yaml.{n.attr}"
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "yaml":
            for a in n.names:
                if a.name in LOADERS or a.name == "*":
                    yield n.lineno, f"from {n.module} import {a.name}"


def findings(src: Path = SRC) -> list[str]:
    out = []
    for p in sorted(src.rglob("*.py")):
        rel = p.relative_to(src).as_posix()
        if rel in ALLOWED:
            continue
        out += [f"src/rplat/{rel}:{line}: {what}: read YAML with rplat.yamlfile.load" for line, what in _uses(p)]
    return out


def test_yaml_is_read_only_through_the_shared_loader():
    assert findings() == []


def test_the_rule_catches_a_direct_load(tmp_path):
    (tmp_path / "bad.py").write_text(
        "import yaml\nyaml.safe_load('a: 1')\nfrom yaml import CSafeLoader\nyaml.load('a', Loader=yaml.SafeLoader)\n"
    )
    (tmp_path / "ok.py").write_text(
        "import yaml\nfrom rplat import yamlfile\nyamlfile.load('a: 1')\nyaml.safe_dump({})\nexcept_ = yaml.YAMLError\n"
    )
    got = findings(tmp_path)
    assert len(got) == 4 and all("bad.py" in g for g in got), got
