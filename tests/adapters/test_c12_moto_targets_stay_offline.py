"""The moto conformance targets must not reach a real service even when the environment points at one."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("moto")
sys.path.insert(0, str(Path(__file__).parents[1] / "conformance"))
from harness import _s3_b2_style_under_moto, _s3_under_moto  # noqa: E402

JUNK = {
    "RPLAT_S3_ENDPOINT": "https://offline.invalid",
    "RPLAT_S3_BUCKET": "not-mine",
    "RPLAT_S3_PROVIDER": "r2",
    "RPLAT_S3_ACCESS_KEY_ID": "junk",
    "RPLAT_S3_SECRET_ACCESS_KEY": "junk",
    "RPLAT_S3_REGION": "auto",
    "RPLAT_BLOB_DIR": "/nonexistent",
    "R2_ACCOUNT_ID": "junk",
    "AWS_ENDPOINT_URL": "https://offline.invalid",
    "AWS_ENDPOINT_URL_S3": "https://offline.invalid",
    "AWS_ACCESS_KEY_ID": "junk",
    "AWS_CONFIG_FILE": "/nonexistent/c",
    "AWS_SHARED_CREDENTIALS_FILE": "/nonexistent/s",
    "AWS_SECRET_ACCESS_KEY": "junk",
    "AWS_PROFILE": "junk",
    "AWS_ENDPOINT_URL_S3_X": "https://offline.invalid",
}


@pytest.mark.parametrize("factory", [_s3_under_moto, _s3_b2_style_under_moto])
def test_junk_environment_is_ignored(factory, monkeypatch, tmp_path):
    for k, v in JUNK.items():
        monkeypatch.setenv(k, v)
    with factory(tmp_path) as store:
        store.put("a/b", b"x")
        assert store.get("a/b") == b"x"
        assert "offline.invalid" not in store.store_id()


def test_quota_fixture_style_client_ignores_junk(monkeypatch):
    """The fixture in tests/store/test_quota.py: a boto3 client built under moto with the shared guard."""
    import boto3
    from moto import mock_aws
    from offline_env import offline_env

    from rplat.adapters.blob.s3 import S3BlobStore

    for k, v in JUNK.items():
        monkeypatch.setenv(k, v)
    with offline_env(), mock_aws():
        client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="t", aws_secret_access_key="t")
        client.create_bucket(Bucket="rplat-test-bucket")
        st = S3BlobStore(bucket="rplat-test-bucket", client=client)
        st.put("k", b"v")
        assert st.get("k") == b"v"


def test_provider_options_fixture_guard_clears_profile(monkeypatch):
    """The provider-option tests build a real client: an inherited AWS_PROFILE must not reach it."""
    import os

    from offline_env import offline_env

    from rplat.adapters.blob.s3 import S3BlobStore

    for k, v in JUNK.items():
        monkeypatch.setenv(k, v)
    with offline_env(RPLAT_S3_ACCESS_KEY_ID="test", RPLAT_S3_SECRET_ACCESS_KEY="test"):
        assert not [k for k in os.environ if k.startswith(("AWS_", "R2_", "RPLAT_S3_ENDPOINT"))]
        assert S3BlobStore(bucket="b").s3.meta.region_name == "auto"
