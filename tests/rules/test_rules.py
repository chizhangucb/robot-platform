import subprocess
from pathlib import Path

import pytest
import rules_lib as r

ROOT = Path(__file__).resolve().parents[2]
DASH = r.EM_DASH


def git(cwd, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    return tmp_path


def add(repo, name, text):
    p = repo / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    git(repo, "add", name)


# ---- the real repo ----


def test_repo_has_no_em_dash():
    assert r.em_dash_findings(ROOT) == []


def test_repo_import_boundary():
    assert r.import_boundary_findings(ROOT) == []


def test_import_allowlist_is_empty():
    assert r.IMPORT_ALLOWLIST == frozenset()


def test_repo_has_no_secrets():
    assert r.secret_findings(ROOT) == []


def test_repo_env_is_ignored():
    assert r.env_ignore_findings(ROOT) == []


# ---- em dash ----


def test_em_dash_fails_and_names_file(repo):
    add(repo, "docs/a.md", f"one\ntwo {DASH} three\n")
    assert r.em_dash_findings(repo) == ["rule no-em-dash: docs/a.md:2"]


def test_em_dash_passes_on_plain_text_and_binary(repo):
    add(repo, "a.md", "plain - hyphen and -- double\n")
    (repo / "b.bin").write_bytes(b"\xff\xfe" + DASH.encode() + b"\x00")
    git(repo, "add", "b.bin")
    assert r.em_dash_findings(repo) == []


def test_em_dash_ignores_untracked(repo):
    add(repo, "a.md", "ok\n")
    (repo / "untracked.md").write_text(DASH, encoding="utf-8")
    assert r.em_dash_findings(repo) == []


def commit(repo, msg):
    git(repo, "commit", "-q", "--allow-empty", "-m", msg)


def test_commit_message_with_em_dash_fails(repo):
    commit(repo, "base")
    git(repo, "branch", "base")
    commit(repo, f"bad {DASH} subject")
    found = r.commit_message_findings(repo, "base")
    assert len(found) == 1 and found[0].startswith("rule no-em-dash: commit message ")


def test_commit_message_clean_passes(repo):
    commit(repo, "base")
    git(repo, "branch", "base")
    commit(repo, "good subject\n\nbody - fine")
    assert r.commit_message_findings(repo, "base") == []


def test_commit_before_base_is_not_scanned(repo):
    commit(repo, f"old {DASH} history")
    git(repo, "branch", "base")
    commit(repo, "new")
    assert r.commit_message_findings(repo, "base") == []


# ---- import boundary ----


def src(repo, name, text):
    add(repo, f"src/rplat/{name}", text)


def test_import_boundary_fails_on_vendor_import_outside_adapters(repo):
    src(repo, "eval/x.py", "import boto3\n")
    assert r.import_boundary_findings(repo, frozenset()) == [
        "rule import-boundary: src/rplat/eval/x.py imports boto3 outside rplat.adapters"
    ]


def test_import_boundary_catches_from_and_lazy_imports(repo):
    src(repo, "a.py", "from sqlalchemy.orm import sessionmaker\n")
    src(repo, "b.py", "def f():\n    import torch.nn\n")
    assert set(r.vendor_imports(repo)) == {"src/rplat/a.py", "src/rplat/b.py"}


def test_import_boundary_ignores_strings_comments_and_relative(repo):
    src(repo, "a.py", "# import boto3\nx = 'import torch'\nfrom . import mcap\n")
    assert r.import_boundary_findings(repo, frozenset()) == []


def test_import_boundary_allows_adapters(repo):
    src(repo, "adapters/s3.py", "import boto3\n")
    assert r.import_boundary_findings(repo, frozenset()) == []


def test_import_boundary_allowlisted_violator_passes(repo):
    src(repo, "store/meta.py", "import sqlalchemy\n")
    assert r.import_boundary_findings(repo, frozenset({"src/rplat/store/meta.py"})) == []


def test_import_boundary_fails_when_allowlisted_file_is_clean(repo):
    src(repo, "store/meta.py", "import json\n")
    found = r.import_boundary_findings(repo, frozenset({"src/rplat/store/meta.py"}))
    assert found == [
        "rule import-boundary: src/rplat/store/meta.py no longer violates, remove it from IMPORT_ALLOWLIST"
    ]


def test_import_boundary_fails_when_allowlisted_file_is_gone(repo):
    src(repo, "other.py", "x = 1\n")
    assert r.import_boundary_findings(repo, frozenset({"src/rplat/store/gone.py"}))


def test_vendor_list_covers_required_sdks():
    required = "boto3 botocore sqlalchemy anthropic openai mujoco pymodbus asyncua lerobot torch mcap zmq supabase"
    assert set(required.split()) <= r.VENDOR_SDKS


# ---- secrets ----

FAKE = {
    "aws": "AK" + "IA" + "ABCDEFGHIJKLMNOP",
    "sk": "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0k1",
    "jwt": "ey" + "Jhbgci0iJIUzI1NiJ9." + "ey" + "Jyb2xlIjoic2VydmljZSJ9." + "abcDEF123_-xyz789",
    "pem": "-----BEGIN " + "RSA PRIVATE KEY-----",
}


@pytest.mark.parametrize("kind", FAKE)
def test_secret_fails_and_names_file(repo, kind):
    add(repo, "cfg.txt", f"line\nvalue={FAKE[kind]}\n")
    found = r.secret_findings(repo)
    assert len(found) == 1 and "cfg.txt:2" in found[0] and "no-secrets" in found[0]


def test_secret_passes_on_ordinary_text(repo):
    add(repo, "cfg.txt", "task-list sk-short AKIA_lower eyJ-not-a-token\nSUPABASE_KEY=\n")
    assert r.secret_findings(repo) == []


def test_env_not_ignored_fails(repo):
    add(repo, "a.txt", "x")
    assert r.env_ignore_findings(repo) == ["rule no-secrets: .env is not git-ignored"]


def test_env_ignored_passes(repo):
    add(repo, ".gitignore", ".env\n")
    assert r.env_ignore_findings(repo) == []


def test_env_tracked_fails(repo):
    add(repo, ".gitignore", ".env\n")
    (repo / ".env").write_text("A=b")
    git(repo, "add", "-f", ".env")
    assert "rule no-secrets: .env is tracked" in r.env_ignore_findings(repo)
