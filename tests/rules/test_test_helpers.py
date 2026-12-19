"""No test imports from a conftest (CHI-989).

Every test folder has its own ``conftest.py`` and pytest loads them all under the one module name ``conftest``,
so ``from conftest import X`` gets whichever folder's conftest loaded last: ``pytest tests/station tests/rescue``
failed to collect. Shared helpers live in ``tests/_helpers/`` and are imported as ``_helpers.<module>``."""

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]


def conftest_imports(source: str, name: str) -> list[str]:
    tree = ast.parse(source, filename=name)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "conftest":
            found.append(f"{name}:{node.lineno}")
        elif isinstance(node, ast.Import) and any(a.name.split(".")[0] == "conftest" for a in node.names):
            found.append(f"{name}:{node.lineno}")
    return found


def test_no_test_imports_from_a_conftest():
    found = [
        hit
        for path in sorted(TESTS.rglob("*.py"))
        for hit in conftest_imports(path.read_text(encoding="utf-8"), str(path.relative_to(TESTS)))
    ]
    assert not found, "imports from conftest (move the helper to tests/_helpers/): " + "; ".join(found)


def test_the_check_sees_both_import_forms():
    source = (
        "from conftest import SWAP\nimport conftest\nimport conftest_like\nfrom _helpers.station_world import SWAP\n"
    )
    assert conftest_imports(source, "probe.py") == ["probe.py:1", "probe.py:2"]
