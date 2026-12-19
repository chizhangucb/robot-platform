"""Rule: a blob store is built only where the storage cap is applied, so no code path can skip it.

Only ``rplat.adapters`` (the adapters themselves), ``rplat.store`` (the quota layer) and ``rplat.platform`` (which
wraps what it builds) may construct a blob adapter or ask the registry for one. Everything else gets its blobs
from ``Platform.blob``. Tests may build adapters directly.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "rplat"
ALLOWED = ("adapters/", "store/", "platform.py", "slots/")  # slots/ defines the registry's create()


def _calls(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        if name.endswith("BlobStore"):
            yield n.lineno, f"builds {name} directly"
        if name == "create" and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "blob":
            yield n.lineno, 'asks the registry for a blob adapter (create("blob", ...))'


def findings(src: Path = SRC) -> list[str]:
    out = []
    for p in sorted(src.rglob("*.py")):
        rel = p.relative_to(src).as_posix()
        if rel.startswith(ALLOWED):
            continue
        out += [f"src/rplat/{rel}:{line}: {why}" for line, why in _calls(p)]
    return out


def test_nothing_outside_the_quota_layer_builds_a_blob_store():
    assert findings() == []


def test_the_rule_catches_a_direct_build(tmp_path):
    (tmp_path / "bad.py").write_text("from x import S3BlobStore\nS3BlobStore(bucket='b')\n"
                                     "from rplat.slots import create\ncreate('blob', 's3')\n")
    (tmp_path / "ok.py").write_text("def f(platform):\n    return platform.blob\n")
    got = findings(tmp_path)
    assert len(got) == 2 and all("bad.py" in g for g in got)
