"""Secrets from files (``NAME_FILE``, ``rplat.secretfile``) and their use by the Postgres and S3 adapters.

The on-prem stack (``deploy/compose.yaml``) gives the server only the path of each secret's file, never the value.
"""

from __future__ import annotations

import pytest

from rplat.secretfile import SecretFileError, env_secret, read_secret_file

VALUE = "SNTLa1b2$c3d4'e5\"f6`g7"  # a sentinel with the characters a shell or compose would expand or strip


def _file(tmp_path, data: bytes, name: str = "s"):
    f = tmp_path / name
    f.write_bytes(data)
    return f


@pytest.mark.parametrize("data", [VALUE.encode(), VALUE.encode() + b"\n"])
def test_the_file_is_read_raw_with_one_trailing_line_break_dropped(tmp_path, data):
    assert read_secret_file(_file(tmp_path, data), "X_FILE") == VALUE


@pytest.mark.parametrize(
    ("data", "why"),
    [
        (b"", "is empty"),
        (b"\n", "is empty"),
        (VALUE.encode() + b"\n\n", "one line"),
        (VALUE.encode() + b"\nmore", "one line"),
        (VALUE.encode() + b"\r\n", "one line"),
        (b"\n" + VALUE.encode(), "one line"),
        (VALUE.encode() + b"\0", "one line"),
        (b"\xff\xfe" + b"x" * 20, "UTF-8"),
    ],
)
def test_a_file_that_is_not_one_line_of_text_is_refused_by_name_without_its_value(tmp_path, data, why):
    with pytest.raises(SecretFileError, match=why) as e:
        read_secret_file(_file(tmp_path, data), "X_FILE")
    assert str(e.value).startswith("X_FILE: ") and VALUE not in str(e.value)


def test_a_missing_file_or_a_folder_is_refused(tmp_path):
    with pytest.raises(SecretFileError, match="X_FILE: no file at"):
        read_secret_file(tmp_path / "nope", "X_FILE")
    with pytest.raises(SecretFileError, match="is a folder"):
        read_secret_file(tmp_path, "X_FILE")


def test_env_secret_reads_the_file_or_the_variable_and_refuses_both(tmp_path, monkeypatch):
    f = _file(tmp_path, VALUE.encode() + b"\n")
    monkeypatch.delenv("X", raising=False)
    monkeypatch.delenv("X_FILE", raising=False)
    assert env_secret("X") is None
    monkeypatch.setenv("X", "plain")
    assert env_secret("X") == "plain"
    monkeypatch.setenv("X_FILE", str(f))
    with pytest.raises(SecretFileError, match="both X and X_FILE are set") as e:
        env_secret("X")
    assert "plain" not in str(e.value)
    monkeypatch.delenv("X")
    assert env_secret("X") == VALUE
    monkeypatch.setenv("X_FILE", "")
    with pytest.raises(SecretFileError, match="X_FILE is set but empty"):
        env_secret("X")
    monkeypatch.setenv("X_FILE", str(tmp_path / "gone"))
    with pytest.raises(SecretFileError, match="X_FILE: no file at"):
        env_secret("X")


# ---------- the adapters ----------


@pytest.fixture
def clean(monkeypatch):
    for k in (
        "RPLAT_PG_PASSWORD",
        "RPLAT_PG_PASSWORD_FILE",
        "RPLAT_S3_ACCESS_KEY_ID",
        "RPLAT_S3_ACCESS_KEY_ID_FILE",
        "RPLAT_S3_SECRET_ACCESS_KEY",
        "RPLAT_S3_SECRET_ACCESS_KEY_FILE",
    ):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_postgres_password_comes_from_its_file_as_a_connect_argument(tmp_path, clean):
    from rplat.adapters.meta.postgres import password_args

    clean.setenv("RPLAT_PG_PASSWORD_FILE", str(_file(tmp_path, VALUE.encode() + b"\n")))
    assert password_args("postgresql://rplat@db:5432/rplat") == {"password": VALUE}


def test_postgres_without_a_password_setting_is_unchanged(clean):
    from rplat.adapters.meta.postgres import password_args

    assert password_args("postgresql://rplat:pw@db:5432/rplat") == {}


def test_postgres_refuses_a_password_in_the_url_and_another_from_a_file(tmp_path, clean):
    from rplat.adapters.meta.postgres import password_args

    clean.setenv("RPLAT_PG_PASSWORD_FILE", str(_file(tmp_path, VALUE.encode())))
    with pytest.raises(ValueError, match="give only one") as e:
        password_args("postgresql://rplat:pwSNTL9@db:5432/rplat")
    assert VALUE not in str(e.value) and "pwSNTL9" not in str(e.value)


def test_postgres_store_refuses_an_unreadable_password_file_before_connecting(tmp_path, clean):
    from rplat.adapters.meta.postgres import PostgresStore

    clean.setenv("RPLAT_PG_PASSWORD_FILE", str(tmp_path / "missing"))
    with pytest.raises(SecretFileError, match="RPLAT_PG_PASSWORD_FILE: no file at"):
        PostgresStore("postgresql://rplat@127.0.0.1:1/rplat")


def test_s3_client_takes_its_key_from_the_files(tmp_path, clean):
    from rplat.adapters.blob.s3 import S3BlobStore

    clean.setenv("RPLAT_S3_ACCESS_KEY_ID_FILE", str(_file(tmp_path, b"GKsentinel0001\n", "id")))
    clean.setenv("RPLAT_S3_SECRET_ACCESS_KEY_FILE", str(_file(tmp_path, VALUE.encode() + b"\n", "key")))
    creds = S3BlobStore(bucket="b", endpoint_url="http://127.0.0.1:1").s3._request_signer._credentials
    assert (creds.access_key, creds.secret_key) == ("GKsentinel0001", VALUE)


def test_s3_refuses_a_key_given_twice(tmp_path, clean):
    from rplat.adapters.blob.s3 import S3BlobStore

    clean.setenv("RPLAT_S3_SECRET_ACCESS_KEY", "plain")
    clean.setenv("RPLAT_S3_SECRET_ACCESS_KEY_FILE", str(_file(tmp_path, VALUE.encode())))
    with pytest.raises(SecretFileError, match="both RPLAT_S3_SECRET_ACCESS_KEY and RPLAT_S3_SECRET_ACCESS_KEY_FILE"):
        S3BlobStore(bucket="b", endpoint_url="http://127.0.0.1:1")
