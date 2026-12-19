"""The server a station syncs into: read from its own config, never from the station's settings, never the
station's own store, and named without a secret."""

import os

import pytest

from rplat.config import ConfigError
from rplat.platform import Platform
from rplat.store.sync import ServerSpec, server_problem


def write(tmp_path, text, name="server.yaml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def sqlite_server(tmp_path, extra=""):
    return write(
        tmp_path,
        f"meta: {{adapter: sqlite, config: {{path: {tmp_path}/srv/meta.db}}}}\n"
        f"blob: {{adapter: local, config: {{root: {tmp_path}/srv/blobs}}}}\n{extra}",
    )


def test_the_station_settings_never_apply_to_the_server(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_META", "postgres")
    monkeypatch.setenv("RPLAT_BLOB", "s3")
    monkeypatch.setenv("RPLAT_QUOTA_BYTES", "5")
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "station"))
    spec = ServerSpec.load(sqlite_server(tmp_path, "quota: {cap_bytes: 123456}\n"))
    assert spec.config.meta.adapter == "sqlite" and spec.config.blob.adapter == "local"
    assert spec.config.cap_bytes == 123456
    assert os.environ["RPLAT_META"] == "postgres" and os.environ["RPLAT_QUOTA_BYTES"] == "5"  # put back after
    (tmp_path / "srv").mkdir()
    srv = spec.connect()
    assert srv.blob.cap == 123456 and srv.meta.path == f"{tmp_path}/srv/meta.db"
    assert os.environ["RPLAT_BLOB"] == "s3"


def test_a_server_config_names_both_stores_and_every_path(tmp_path):
    with pytest.raises(ConfigError, match="names its own blob store"):
        ServerSpec.load(write(tmp_path, f"meta: {{adapter: sqlite, config: {{path: {tmp_path}/m.db}}}}\n"))
    with pytest.raises(ConfigError, match="must give path itself"):
        ServerSpec.load(
            write(tmp_path, f"meta: {{adapter: sqlite}}\nblob: {{adapter: local, config: {{root: {tmp_path}/b}}}}\n")
        )
    with pytest.raises(ConfigError, match="must give root itself"):
        ServerSpec.load(
            write(tmp_path, f"meta: {{adapter: sqlite, config: {{path: {tmp_path}/m.db}}}}\nblob: {{adapter: local}}\n")
        )
    with pytest.raises(ConfigError, match="unknown keys"):
        ServerSpec.load(write(tmp_path, "metas: {}\n"))
    with pytest.raises(ConfigError, match="no adapter"):
        ServerSpec.load(
            write(
                tmp_path,
                f"meta: {{adapter: nosuch, config: {{path: {tmp_path}/m.db}}}}\n"
                f"blob: {{adapter: local, config: {{root: {tmp_path}/b}}}}\n",
            )
        )
    with pytest.raises(ConfigError, match="no such server config"):
        ServerSpec.load(tmp_path / "missing.yaml")


def test_a_fake_store_is_refused_unless_fakes_are_allowed(tmp_path, monkeypatch):
    monkeypatch.delenv("RPLAT_ALLOW_FAKES", raising=False)
    p = write(tmp_path, f"meta: {{adapter: fake}}\nblob: {{adapter: local, config: {{root: {tmp_path}/b}}}}\n")
    with pytest.raises(ConfigError, match="fake"):
        ServerSpec.load(p)


def test_a_server_is_named_without_its_password(tmp_path):
    def spec(pw, host="db.example"):
        return ServerSpec.load(
            write(
                tmp_path,
                f"meta: {{adapter: postgres, config: {{url: "
                f"'postgresql://rplat:{pw}@{host}:5432/rplat'}}}}\n"
                "blob: {adapter: local, config: {root: /srv/blobs}}\n",
                f"{pw}.yaml",
            )
        )

    a, b, c = spec("hunter2secret"), spec("other0secret"), spec("hunter2secret", "db2.example")
    assert a.identity == b.identity != c.identity
    assert "hunter2" not in a.identity + a.label and "postgres" in a.label


def test_the_station_own_store_is_refused_before_anything_connects(tmp_path):
    station = Platform.ephemeral(tmp_path / "station")
    own_meta = write(
        tmp_path,
        f"meta: {{adapter: sqlite, config: {{path: {tmp_path}/station/meta.db}}}}\n"
        f"blob: {{adapter: local, config: {{root: {tmp_path}/srv/blobs}}}}\n",
        "a.yaml",
    )
    assert "this station's own" in ServerSpec.load(own_meta).problem_with(station)
    in_home = write(
        tmp_path,
        f"meta: {{adapter: sqlite, config: {{path: {tmp_path}/srv/meta.db}}}}\n"
        f"blob: {{adapter: local, config: {{root: {tmp_path}/station}}}}\n",
        "b.yaml",
    )
    assert "overlaps this station's home" in ServerSpec.load(in_home).problem_with(station)
    ok = sqlite_server(tmp_path)
    assert ServerSpec.load(ok).problem_with(station) is None


def test_the_built_stores_are_checked_again_when_the_sync_connects(tmp_path):
    station = Platform.ephemeral(tmp_path / "station")
    assert "meta store is this station's own" in server_problem(station, station)
    other = Platform.ephemeral(tmp_path / "station" / "nested")
    assert "overlaps this station's home" in server_problem(station, other)
