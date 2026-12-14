"""The moto conformance targets must not reach a real service even when the environment points at one."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("moto")
sys.path.insert(0, str(Path(__file__).parents[1] / "conformance"))
from harness import _s3_b2_style_under_moto, _s3_under_moto  # noqa: E402

JUNK = {"RPLAT_S3_ENDPOINT": "https://offline.invalid", "RPLAT_S3_BUCKET": "not-mine",
        "RPLAT_S3_PROVIDER": "r2", "RPLAT_S3_ACCESS_KEY_ID": "junk", "RPLAT_S3_SECRET_ACCESS_KEY": "junk",
        "RPLAT_S3_REGION": "auto", "RPLAT_BLOB_DIR": "/nonexistent", "R2_ACCOUNT_ID": "junk",
        "AWS_ENDPOINT_URL": "https://offline.invalid", "AWS_ENDPOINT_URL_S3": "https://offline.invalid",
        "AWS_ACCESS_KEY_ID": "junk", "AWS_SECRET_ACCESS_KEY": "junk", "AWS_PROFILE": "junk"}


@pytest.mark.parametrize("factory", [_s3_under_moto, _s3_b2_style_under_moto])
def test_junk_environment_is_ignored(factory, monkeypatch, tmp_path):
    for k, v in JUNK.items():
        monkeypatch.setenv(k, v)
    with factory(tmp_path) as store:
        store.put("a/b", b"x")
        assert store.get("a/b") == b"x"
        assert "offline.invalid" not in store.store_id()
