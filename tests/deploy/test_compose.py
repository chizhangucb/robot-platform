"""deploy/compose.yaml (C11): the server, Postgres and Garage on one box, for a site with no cloud access.

Offline: reads the compose file as data, runs its embedded shell scripts with ``sh`` (``/run/secrets`` pointed at a
temporary folder), and builds the server's config and stores from the environment compose gives it (no connection).
``docker compose config`` runs when the docker CLI is here and is skipped, by name, when it is not. The stack itself
runs in ``test_onprem_live.py``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import urllib3  # noqa: F401  imported here, not in a test: its import probes IPv6 with a socket, which tests may not open
from deploy_kit import (
    COMPOSE,
    DEPLOY,
    ROOT,
    SECRETS,
    compose,
    fresh_secrets,
    script,
    service_env,
    write_env,
    write_secrets,
)

DIGEST = re.compile(r"^(?P<name>[a-z0-9./-]+):(?P<tag>[A-Za-z0-9._-]+)@sha256:[0-9a-f]{64}$")
#: where each pulled image comes from: Docker's official library, or the project's own published image
SOURCES = {"postgres": "postgres", "gateway": "nginx"}
#: environment variables that would carry a secret's value; none may be set on any service
SECRET_VARS = {
    "POSTGRES_PASSWORD",
    "GARAGE_RPC_SECRET",
    "GARAGE_DEFAULT_ACCESS_KEY",
    "GARAGE_DEFAULT_SECRET_KEY",
    "GARAGE_ACCESS_KEY_ID",
    "GARAGE_SECRET_ACCESS_KEY",
    "GARAGE_ADMIN_TOKEN",
    "GARAGE_METRICS_TOKEN",
    "RPLAT_PG_PASSWORD",
    "RPLAT_S3_ACCESS_KEY_ID",
    "RPLAT_S3_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "PGPASSWORD",
}
#: which secret files each service is handed, and no other
NEEDS = {
    "preflight": set(SECRETS),
    "postgres": {"postgres_password"},
    "garage": {"garage_rpc_secret", "s3_access_key_id", "s3_secret_access_key"},
    "server": {"postgres_password", "s3_access_key_id", "s3_secret_access_key"},
    "station": {"postgres_password", "s3_access_key_id", "s3_secret_access_key"},
    "gateway": set(),
}


# ---------- images ----------


def test_every_pulled_image_is_pinned_by_version_and_digest():
    services = compose()["services"]
    pulled = {n: s["image"] for n, s in services.items() if "build" not in s and n != "station"}
    assert set(pulled) == set(SOURCES)
    for name, image in pulled.items():
        m = DIGEST.match(image)
        assert m, f"{name}: {image} is not name:version@sha256:<digest>"
        assert m["name"] == SOURCES[name], f"{name}: {m['name']} is not the project's own image"
        assert m["tag"] != "latest" and re.search(r"\d", m["tag"]), f"{name}: tag {m['tag']} names no version"


def test_garage_is_the_pinned_garage_binary_on_the_pinned_alpine_image_already_in_the_stack():
    c = compose()
    g = c["services"]["garage"]
    lines = [ln.strip() for ln in g["build"]["dockerfile_inline"].splitlines() if ln.strip()]
    assert len(lines) == 2
    base = lines[0].removeprefix("FROM ")
    assert base == c["x-nginx-image"], "the shell comes from the image the gateway already pins"
    copy = re.fullmatch(r"COPY --from=(\S+) /garage /garage", lines[1])
    assert copy and copy[1] == c["x-garage-image"]
    m = DIGEST.match(copy[1])
    assert m and m["name"] == "dxflrs/garage" and m["tag"] == "v2.6.0"
    assert g["image"] == "rplat-onprem-garage:local"
    assert g["build"]["context"] == "..", "the repo root, whose .dockerignore keeps deploy/secrets out"


def test_built_images_come_from_the_repo_dockerfile_whose_bases_are_pinned():
    services = compose()["services"]
    base = services["preflight"]["build"]
    assert (DEPLOY / base["context"] / base["dockerfile"]).resolve() == ROOT / "Dockerfile"
    server = services["server"]["build"]
    assert server["additional_contexts"] == {"rplat-base": "service:preflight"}
    lines = [ln.strip() for ln in server["dockerfile_inline"].splitlines() if ln.strip()]
    assert lines[0] == "FROM rplat-base", "the server image extends the repo image, it does not restate it"
    assert "RUN uv sync --frozen --no-dev --extra postgres" in lines
    assert lines[-1] == "USER rplat", "the server runs as the repo image's unprivileged user"
    froms = [ln.split()[1] for ln in (ROOT / "Dockerfile").read_text().splitlines() if ln.startswith("FROM ")]
    copies = re.findall(r"--from=(\S+)", (ROOT / "Dockerfile").read_text())
    for ref in froms + copies:
        assert re.search(r"@sha256:[0-9a-f]{64}$", ref), f"Dockerfile base {ref} is not pinned by digest"
    assert services["station"]["image"] == services["server"]["image"]


# ---------- networks ----------


def test_only_the_gateway_has_a_route_out_and_it_holds_no_secret():
    c = compose()
    assert c["networks"]["backend"] == {"internal": True}
    s = c["services"]
    for name in ("server", "postgres", "garage", "station"):
        assert s[name]["networks"] == ["backend"], f"{name} may reach a network with a route out"
    assert s["preflight"]["network_mode"] == "none"
    assert sorted(s["gateway"]["networks"]) == ["backend", "edge"]
    assert [n for n, v in s.items() if "edge" in v.get("networks", [])] == ["gateway"]
    assert [n for n, v in s.items() if "ports" in v] == ["gateway"]
    assert not [n for n, v in s.items() if "network_mode" in v and v["network_mode"] != "none"]
    gw = s["gateway"]
    assert "environment" not in gw and "env_file" not in gw and "volumes" not in gw and "secrets" not in gw
    assert "$" not in str({k: v for k, v in gw.items() if k != "ports"}), "the gateway reads nothing from deploy/.env"
    assert gw["user"] == "101:101"


def test_the_gateway_relays_to_the_server_and_nothing_else():
    conf = script("gateway")
    assert "http {" not in conf and "stream {" in conf
    assert re.findall(r"^\s*listen\s+(\S+);", conf, re.M) == ["8000"]
    assert "set $rplat_server server:8000;" in conf and "proxy_pass $rplat_server;" in conf
    assert "resolver 127.0.0.11" in conf, "the server's address is looked up again after a restart"


def test_the_port_binds_to_this_machine_only_unless_told():
    (port,) = compose()["services"]["gateway"]["ports"]
    assert port == "${RPLAT_BIND:-127.0.0.1}:${RPLAT_PORT:-8000}:8000"


# ---------- secrets ----------


def test_secrets_are_files_in_the_secrets_folder_and_each_service_gets_only_its_own():
    c = compose()
    assert set(c["secrets"]) == set(SECRETS)
    for name, spec in c["secrets"].items():
        assert spec == {"file": f"${{RPLAT_SECRETS_DIR:-./secrets}}/{name}"}, name
    for name, svc in c["services"].items():
        assert set(svc.get("secrets", [])) == NEEDS[name], f"{name} gets secrets it does not need, or lacks one"


def test_no_service_has_a_secret_in_its_environment_only_the_path_of_its_file():
    text = COMPOSE.read_text(encoding="utf-8")
    assert ":?" not in text, "nothing is read from deploy/.env as a required secret any more"
    for name, svc in compose()["services"].items():
        env = service_env(name, {})
        assert not SECRET_VARS & set(env), f"{name} has {sorted(SECRET_VARS & set(env))} in its environment"
        files = {k: v for k, v in env.items() if k.endswith("_FILE")}
        for k, v in files.items():
            assert v.startswith("/run/secrets/") and v.removeprefix("/run/secrets/") in svc["secrets"], (name, k)
        for k, v in env.items():
            if "://" in v:
                assert urlsplit(v).password is None, f"{name}: {k} holds a password"
    assert service_env("postgres", {})["POSTGRES_PASSWORD_FILE"] == "/run/secrets/postgres_password"
    assert service_env("garage", {})["GARAGE_RPC_SECRET_FILE"] == "/run/secrets/garage_rpc_secret"
    srv = service_env("server", {})
    assert (srv["RPLAT_PG_URL"], srv["RPLAT_PG_PASSWORD_FILE"]) == (
        "postgresql://rplat@postgres:5432/rplat",
        "/run/secrets/postgres_password",
    )
    assert (srv["RPLAT_S3_ACCESS_KEY_ID_FILE"], srv["RPLAT_S3_SECRET_ACCESS_KEY_FILE"]) == (
        "/run/secrets/s3_access_key_id",
        "/run/secrets/s3_secret_access_key",
    )


def test_secrets_and_env_files_are_git_ignored_untracked_and_out_of_the_build_context():
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert "deploy/.env" in ignore and "deploy/secrets" in ignore, "a secret could reach an image build"
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a checkout")
    for path in ("deploy/.env", "deploy/secrets/postgres_password", "deploy/secrets/anything"):
        assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, path
    tracked = subprocess.run(["git", "ls-files", "deploy"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert not [t for t in tracked if Path(t).name.startswith(".env") or t.startswith("deploy/secrets/")]


def _preflight(tmp_path: Path, values: dict[str, str | bytes] | None = None) -> subprocess.CompletedProcess:
    """Run the preflight script with /run/secrets at a temporary folder holding ``values`` (bytes as written)."""
    folder = tmp_path / "run-secrets"
    write_secrets(folder, {k: v for k, v in (values or {}).items() if isinstance(v, str)})
    for k, v in (values or {}).items():
        if isinstance(v, bytes):
            (folder / k).write_bytes(v)
            (folder / k).chmod(0o400)
    return subprocess.run(
        ["sh", "-c", script("preflight").replace("/run/secrets", str(folder))],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_preflight_passes_fresh_secrets(tmp_path):
    r = _preflight(tmp_path, fresh_secrets())
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "preflight: secrets ok"


def test_preflight_takes_a_file_with_or_without_its_one_trailing_line_break(tmp_path):
    values: dict[str, str | bytes] = {k: v.encode() for k, v in fresh_secrets().items()}
    r = _preflight(tmp_path, values)
    assert r.returncode == 0, r.stderr


def _weak(case: str) -> tuple[dict[str, str | bytes], str]:
    env: dict[str, str | bytes] = dict(fresh_secrets())
    if case.startswith("missing:"):
        name = case.split(":")[1]
        del env[name]
        return env, name
    good = fresh_secrets()
    name, value = {
        "short password": ("postgres_password", "a1b2c3d4e5f6g7h8"),
        "placeholder password": ("postgres_password", "changeme-1234567890abcdefgh"),
        "password with url characters": ("postgres_password", "a1b2c3d4e5f6g7h8i9j0k1l2@m3"),
        "password with a dollar": ("postgres_password", "SNTLa1b2c3d4e5f6g7h8i9j0k1$l2m3"),
        "low variety password": ("postgres_password", "ababababababababababababab"),
        "uppercase rpc secret": ("garage_rpc_secret", good["garage_rpc_secret"].upper()),
        "short rpc secret": ("garage_rpc_secret", good["garage_rpc_secret"][:32]),
        "repeated secret key": ("s3_secret_access_key", "0" * 64),
        "key id without GK": ("s3_access_key_id", "AK" + good["s3_access_key_id"][2:]),
        "key id of zeros": ("s3_access_key_id", "GK" + "0" * 24),
        "secret key equal to rpc secret": ("s3_secret_access_key", env["garage_rpc_secret"]),
        "password with a line break": ("postgres_password", good["postgres_password"] + "\nx"),
        "rpc secret with a line break": ("garage_rpc_secret", good["garage_rpc_secret"] + "\n" + "z"),
        "key id with two line breaks": ("s3_access_key_id", (good["s3_access_key_id"] + "\n\n").encode()),
        "secret key with a line break first": ("s3_secret_access_key", "\n" + good["s3_secret_access_key"]),
        "password with a carriage return": ("postgres_password", (good["postgres_password"] + "\r\n").encode()),
        "rpc secret with a NUL": ("garage_rpc_secret", (good["garage_rpc_secret"] + "\0").encode()),
        "empty password file": ("postgres_password", b""),
        "line break only": ("s3_secret_access_key", b"\n"),
    }[case]
    env[name] = value
    return env, name


WEAK = [
    *(f"missing:{n}" for n in SECRETS),
    "short password",
    "placeholder password",
    "password with url characters",
    "password with a dollar",
    "low variety password",
    "uppercase rpc secret",
    "short rpc secret",
    "repeated secret key",
    "key id without GK",
    "key id of zeros",
    "secret key equal to rpc secret",
    "password with a line break",
    "rpc secret with a line break",
    "key id with two line breaks",
    "secret key with a line break first",
    "password with a carriage return",
    "rpc secret with a NUL",
    "empty password file",
    "line break only",
]


def _no_value_printed(r: subprocess.CompletedProcess, values) -> None:
    out = r.stdout + r.stderr
    for value in values:
        v = value.decode(errors="replace") if isinstance(value, bytes) else value
        for part in v.replace("\r", "\n").replace("\0", "\n").split("\n"):
            assert len(part) < 6 or part not in out, "a secret's value was printed"


@pytest.mark.parametrize("case", WEAK)
def test_preflight_refuses_a_weak_or_malformed_secret_by_name_without_printing_it(tmp_path, case):
    env, name = _weak(case)
    r = _preflight(tmp_path, env)
    assert r.returncode == 1, (case, r.stdout, r.stderr)
    assert f"preflight: {name}:" in r.stderr
    assert "preflight: refused" in r.stderr and "secrets ok" not in r.stdout
    _no_value_printed(r, env.values())


def test_preflight_reads_the_file_raw_so_a_dollar_is_never_expanded(tmp_path):
    env, _ = _weak("password with a dollar")
    r = _preflight(tmp_path, env)
    assert "preflight: postgres_password: must be at least 24 of A-Z a-z 0-9 _ -" in r.stderr, r.stderr


def test_preflight_refuses_a_file_others_can_read(tmp_path):
    folder = tmp_path / "run-secrets"
    write_secrets(folder, fresh_secrets())
    (folder / "garage_rpc_secret").chmod(0o444)
    r = subprocess.run(
        ["sh", "-c", script("preflight").replace("/run/secrets", str(folder))],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 1 and "preflight: garage_rpc_secret: the file is open to others" in r.stderr


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="root reads any file")
def test_preflight_refuses_a_file_it_cannot_read(tmp_path):
    folder = tmp_path / "run-secrets"
    write_secrets(folder, fresh_secrets())
    (folder / "s3_secret_access_key").chmod(0o000)
    r = subprocess.run(
        ["sh", "-c", script("preflight").replace("/run/secrets", str(folder))],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 1 and "preflight: s3_secret_access_key: cannot read the file" in r.stderr


def test_preflight_refuses_a_folder_where_a_file_should_be(tmp_path):
    folder = tmp_path / "run-secrets"
    values = fresh_secrets()
    del values["postgres_password"]
    write_secrets(folder, values)
    (folder / "postgres_password").mkdir()
    r = subprocess.run(
        ["sh", "-c", script("preflight").replace("/run/secrets", str(folder))],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 1 and "preflight: postgres_password: no file" in r.stderr


def test_every_other_service_waits_for_preflight():
    s = compose()["services"]
    for name in ("postgres", "garage"):
        assert s[name]["depends_on"]["preflight"] == {"condition": "service_completed_successfully"}
    assert s["server"]["depends_on"] == {
        "postgres": {"condition": "service_healthy"},
        "garage": {"condition": "service_healthy"},
    }
    assert s["station"]["depends_on"] == {"server": {"condition": "service_healthy"}}


# ---------- the server against the bundled services ----------


def test_server_login_fails_closed():
    from rplat.api.app import build_login

    env = service_env("server", {})
    assert (env["RPLAT_LOGIN"], env["RPLAT_ALLOW_FAKE_LOGIN"], env["RPLAT_ALLOW_FAKES"]) == ("", "0", "0")
    assert build_login(env) is None, "no login adapter: every route but health and sign-in answers 401"


@pytest.fixture
def server_env(monkeypatch, tmp_path):
    """The server's compose environment, with /run/secrets at a temporary folder of fresh secret files."""
    values = fresh_secrets()
    folder = write_secrets(tmp_path / "run-secrets", values)
    env = {k: v.replace("/run/secrets", str(folder)) for k, v in service_env("server", {}).items()}
    for k in list(os.environ):
        if k.startswith("RPLAT_"):
            monkeypatch.delenv(k)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)  # no rplat.yaml here: the server's config is its environment only
    return {**env, "secrets": values}


def test_server_config_is_postgres_and_s3(server_env):
    from rplat.adapters.blob.s3 import S3BlobStore
    from rplat.adapters.meta.postgres import PostgresStore
    from rplat.config import Config

    cfg = Config.load(create_home=False)
    assert str(cfg.home) == "/data/home"
    assert cfg.choices()["meta"] == "postgres" and cfg.choices()["blob"] == "s3"
    assert cfg.check("meta") is PostgresStore and cfg.check("blob") is S3BlobStore
    assert cfg.allow_fakes is False and cfg.cap_bytes is None


def test_server_s3_client_points_at_garage_with_path_style(server_env):
    from rplat.adapters.blob.s3 import S3BlobStore

    store = S3BlobStore()  # builds a client; connects to nothing
    assert store.bucket == "rplat"
    assert store.s3.meta.endpoint_url == "http://garage:3900"
    assert store.s3.meta.region_name == compose_region()
    assert store.s3.meta.config.s3["addressing_style"] == "path"
    assert store.s3.meta.config.request_checksum_calculation == "when_required"


def test_server_reads_the_s3_key_from_the_secret_files(server_env):
    from rplat.adapters.blob.s3 import S3BlobStore

    creds = S3BlobStore().s3._request_signer._credentials  # connects to nothing
    assert (creds.access_key, creds.secret_key) == (
        server_env["secrets"]["s3_access_key_id"],
        server_env["secrets"]["s3_secret_access_key"],
    )


def test_server_reads_the_postgres_password_from_its_secret_file(server_env, monkeypatch):
    from rplat.adapters.meta import postgres
    from rplat.adapters.meta._base import SQLBackedStore

    opened = {}
    monkeypatch.setattr(SQLBackedStore, "_open", lambda self, url, args=None: opened.update(url=url, args=args))
    monkeypatch.setattr(postgres, "refuse_open_tables", lambda engine: None)
    monkeypatch.setattr(postgres.PostgresStore, "engine", None, raising=False)
    store = postgres.PostgresStore()
    assert store.url == "postgresql://rplat@postgres:5432/rplat"
    assert opened == {
        "url": "postgresql+psycopg://rplat@postgres:5432/rplat",
        "args": {"password": server_env["secrets"]["postgres_password"]},
    }


def compose_region() -> str:
    return tomllib.loads(script("garage"))["s3_api"]["s3_region"]


def test_station_server_yaml_is_a_sync_target(server_env, tmp_path):
    from rplat.store.sync import ServerSpec

    p = tmp_path / "server.yaml"
    p.write_text(script("server_yaml"), encoding="utf-8")
    spec = ServerSpec.load(p)  # reads the file, connects to nothing
    assert spec.label.startswith("postgres+s3 ")
    for value in server_env["secrets"].values():
        assert value not in p.read_text() and value not in repr(spec)


def test_station_and_server_reach_the_same_stores():
    srv, st = service_env("server", {}), service_env("station", {})
    shared = {k for k in srv if k.startswith(("RPLAT_PG_", "RPLAT_S3_"))}
    assert {"RPLAT_PG_URL", "RPLAT_PG_PASSWORD_FILE", "RPLAT_S3_SECRET_ACCESS_KEY_FILE"} <= shared
    assert all(srv[k] == st[k] for k in shared)
    s = compose()["services"]
    assert s["server"]["secrets"] == s["station"]["secrets"]
    assert st["RPLAT_HOME"] != srv["RPLAT_HOME"]
    assert compose()["services"]["station"]["profiles"] == ["demo"]


# ---------- Garage and Postgres ----------


def test_garage_runs_one_node_with_no_admin_api_and_no_telemetry():
    g = tomllib.loads(script("garage"))
    assert g["replication_factor"] == 1
    assert "admin" not in g and "rpc_secret" not in g
    assert not [k for k in g if "telemetry" in k or "otlp" in k or "trace" in k]
    assert compose_region() == service_env("server", {})["RPLAT_S3_REGION"]
    g = compose()["services"]["garage"]
    assert "command" not in g and g["entrypoint"] == ["sh", "/rplat-garage.sh"]
    assert {"source": "garage_start", "target": "/rplat-garage.sh"} in g["configs"]
    assert script("garage_start").strip().endswith("exec /garage server --single-node --default-bucket")
    assert service_env("garage", {})["RUST_LOG"] == "garage=warn", "at info Garage logs the key id per request"
    health = g["healthcheck"]["test"]
    assert health == ["CMD-SHELL", "/garage bucket info rplat > /dev/null"], "the key id stays out of the health log"


def test_garage_gets_its_key_from_the_files_exactly_and_only_in_its_own_process(tmp_path):
    """The start script with a stub ``garage`` that records the key it was given (in a file, never printed)."""
    values = fresh_secrets()
    folder = write_secrets(tmp_path / "run-secrets", values)
    stub, seen = tmp_path / "garage", tmp_path / "seen"
    stub.write_text(
        '#!/bin/sh\nprintf "%s\\n%s\\n%s\\n" "$GARAGE_DEFAULT_ACCESS_KEY" "$GARAGE_DEFAULT_SECRET_KEY" "$*" > "$SEEN"\n'
    )
    stub.chmod(0o755)
    body = script("garage_start").replace("/run/secrets", str(folder)).replace("exec /garage", f"exec {stub}")
    r = subprocess.run(
        ["sh", "-c", body],
        env={"PATH": os.environ["PATH"], "SEEN": str(seen)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr
    assert seen.read_text().splitlines() == [
        values["s3_access_key_id"],
        values["s3_secret_access_key"],
        "server --single-node --default-bucket",
    ]
    for v in values.values():
        assert v not in r.stdout + r.stderr


def _migrate(tmp_path: Path, files: dict[str, str], fail_on: str = "") -> tuple[subprocess.CompletedProcess, list]:
    """Run the init script against ``files`` with a stub psql that logs each call (one line of args) and fails on
    the file named ``fail_on``."""
    mig, stub, log = tmp_path / "mig", tmp_path / "bin", tmp_path / "psql.log"
    mig.mkdir()
    stub.mkdir()
    for name, sql in files.items():
        (mig / name).write_text(sql)
    (stub / "psql").write_text(
        '#!/bin/sh\necho "$*" >> "$PSQL_LOG"\n'
        'case "$*" in *"$PSQL_FAIL"*) [ -n "$PSQL_FAIL" ] && exit 3;; esac\nexit 0\n'
    )
    (stub / "psql").chmod(0o755)
    r = subprocess.run(
        ["sh", "-c", script("migrate").replace("/rplat-migrations", str(mig))],
        env={
            "PATH": f"{stub}:{os.environ['PATH']}",
            "POSTGRES_USER": "u",
            "POSTGRES_DB": "d",
            "PSQL_LOG": str(log),
            "PSQL_FAIL": fail_on,
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    return r, (log.read_text().splitlines() if log.exists() else [])


def test_postgres_mounts_the_repo_migrations():
    pg = compose()["services"]["postgres"]
    assert "../supabase/migrations:/rplat-migrations:ro" in pg["volumes"]
    assert sorted((ROOT / "supabase" / "migrations").glob("*.sql")), "no migrations to apply"
    assert "POSTGRES_HOST_AUTH_METHOD" not in pg["environment"], "never trust: every TCP login needs the password"
    assert pg["environment"]["POSTGRES_PASSWORD_FILE"] == "/run/secrets/postgres_password"


def test_each_migration_and_its_record_go_in_one_transaction_in_name_order(tmp_path):
    r, calls = _migrate(tmp_path, {"20261215000000_b.sql": "select 2;", "20261214000000_a.sql": "select 1;"})
    assert r.returncode == 0, r.stderr
    applied = [c for c in calls if " -f " in c]
    assert [c.split(" -f ")[1].split()[0].rsplit("/", 1)[1] for c in applied] == [
        "20261214000000_a.sql",
        "20261215000000_b.sql",
    ]
    for c, name in zip(applied, ("20261214000000_a.sql", "20261215000000_b.sql")):
        assert "--single-transaction" in c and "ON_ERROR_STOP=1" in c
        assert f"insert into rplat_onprem_migrations (name) values ('{name}') on conflict do nothing" in c


def test_a_failed_migration_stops_the_rest_and_records_nothing_for_it(tmp_path):
    r, calls = _migrate(
        tmp_path,
        {"20261214000000_a.sql": "", "20261215000000_b.sql": "", "20261216000000_c.sql": ""},
        fail_on="20261215000000_b.sql",
    )
    assert r.returncode != 0
    assert not [c for c in calls if "20261216000000_c.sql" in c], "a later file ran after a failure"


@pytest.mark.parametrize("files", [{}, {"notes.sql": ""}, {"20261214000000_x'; drop table records; --.sql": ""}])
def test_no_migration_or_a_strange_name_is_refused_never_an_empty_database(tmp_path, files):
    r, calls = _migrate(tmp_path, files)
    assert r.returncode != 0 and "not a migration name" in r.stderr
    assert not [c for c in calls if " -f " in c]


def test_postgres_is_healthy_only_when_every_migration_is_recorded():
    probe = compose()["services"]["postgres"]["healthcheck"]["test"][1].replace("$$", "$")
    assert probe.startswith("pg_isready -q -U rplat -d rplat -h 127.0.0.1 && ")
    assert "for f in /rplat-migrations/*.sql" in probe and "from rplat_onprem_migrations where name" in probe


# ---------- the README ----------


def test_readme_explains_every_secret_and_how_to_make_it():
    text = (DEPLOY / "README.md").read_text(encoding="utf-8")
    for name in SECRETS:
        assert f"deploy/secrets/{name}" in text or f"secrets/{name}" in text, name
    assert "openssl rand -hex" in text and "chmod 400" in text and "umask 077" in text
    assert "chown 10001" in text, "on Linux the server's user must be able to read its files"


def test_readme_says_migrations_must_stay_idempotent_and_up_may_need_a_retry():
    text = " ".join((DEPLOY / "README.md").read_text(encoding="utf-8").split())
    assert "idempotent" in text
    assert "retry" in text and "15 s" in text


# ---------- docker compose itself ----------


def _docker_compose() -> list[str]:
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("needs the docker CLI (docker compose) to validate the file")
    if subprocess.run([docker, "compose", "version"], capture_output=True).returncode != 0:
        pytest.skip("needs the docker compose plugin to validate the file")
    return [docker, "compose", "-f", str(COMPOSE)]


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "DOCKER_CONFIG", "DOCKER_HOST")}


def _site(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    values = fresh_secrets()
    folder = write_secrets(tmp_path / "secrets", values)
    return write_env(tmp_path / "site.env", {"RPLAT_SECRETS_DIR": str(folder)}), values


def test_docker_compose_validates_the_file(tmp_path):
    env_file, _ = _site(tmp_path)
    r = subprocess.run(
        [*_docker_compose(), "--env-file", str(env_file), "--profile", "demo", "config", "-q"],
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr


def test_docker_compose_config_shows_no_secret_value_only_the_files(tmp_path):
    env_file, values = _site(tmp_path)
    base = [*_docker_compose(), "--env-file", str(env_file), "--profile", "demo", "config"]
    yml = subprocess.run(base, env=_clean_env(), capture_output=True, text=True, timeout=60)
    js = subprocess.run([*base, "--format", "json"], env=_clean_env(), capture_output=True, text=True, timeout=60)
    assert yml.returncode == 0 and js.returncode == 0, yml.stderr + js.stderr
    for value in values.values():
        assert value not in yml.stdout + yml.stderr + js.stdout + js.stderr, "a secret's value is in compose config"
    c = json.loads(js.stdout)
    assert {k: v["file"] for k, v in c["secrets"].items()} == {n: str(tmp_path / "secrets" / n) for n in SECRETS}
    for name, svc in c["services"].items():
        env = svc.get("environment") or {}
        assert not SECRET_VARS & set(env), name
        assert all(urlsplit(v).password is None for v in env.values() if v and "://" in v), name
        assert {x["source"] for x in svc.get("secrets", [])} == NEEDS[name], name
