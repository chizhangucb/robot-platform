"""Generic S3 settings: the options that make Backblaze B2, R2 and MinIO work, checked on the built client."""
import pytest

pytest.importorskip("moto")

from moto import mock_aws  # noqa: E402

from rplat.adapters.blob.s3 import S3BlobStore, b2_region  # noqa: E402

B2 = "https://s3.us-west-004.backblazeb2.com"


@pytest.fixture(autouse=True)
def _creds(monkeypatch):
    for k in ("RPLAT_S3_PROVIDER", "RPLAT_S3_ENDPOINT", "RPLAT_S3_REGION", "RPLAT_S3_ADDRESSING_STYLE",
              "RPLAT_S3_SIGNATURE_VERSION", "RPLAT_S3_CHECKSUM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RPLAT_S3_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("RPLAT_S3_SECRET_ACCESS_KEY", "test")


def test_b2_region_from_endpoint():
    assert b2_region(B2) == "us-west-004"
    assert b2_region("https://abc.r2.cloudflarestorage.com") is None


@mock_aws
def test_b2_defaults():
    c = S3BlobStore(bucket="b", endpoint_url=B2, provider="b2").s3
    assert c.meta.region_name == "us-west-004"
    assert c.meta.config.request_checksum_calculation == "when_required"
    assert c.meta.config.response_checksum_validation == "when_required"
    assert c.meta.config.s3["addressing_style"] == "path"
    assert c.meta.config.signature_version == "s3v4"


@mock_aws
def test_explicit_options_beat_provider_and_env(monkeypatch):
    monkeypatch.setenv("RPLAT_S3_ADDRESSING_STYLE", "virtual")
    c = S3BlobStore(bucket="b", endpoint_url=B2, provider="b2", region="eu-central-003").s3
    assert c.meta.region_name == "eu-central-003"
    assert c.meta.config.s3["addressing_style"] == "virtual"
    c = S3BlobStore(bucket="b", provider="r2", addressing_style="path", checksum="when_supported").s3
    assert c.meta.region_name == "auto"
    assert c.meta.config.request_checksum_calculation == "when_supported"


@mock_aws
def test_env_selects_provider(monkeypatch):
    monkeypatch.setenv("RPLAT_S3_PROVIDER", "minio")
    c = S3BlobStore(bucket="b").s3
    assert c.meta.config.s3["addressing_style"] == "path"
    assert c.meta.region_name == "us-east-1"


@mock_aws
def test_plain_aws_keeps_old_defaults():
    c = S3BlobStore(bucket="b").s3
    assert c.meta.region_name == "auto"
    assert c.meta.config.s3 is None


@pytest.mark.parametrize("kw", [{"provider": "gcs"}, {"addressing_style": "dns"}, {"checksum": "sometimes"}])
def test_bad_option_is_refused(kw):
    with pytest.raises(ValueError):
        S3BlobStore(bucket="b", **kw)
