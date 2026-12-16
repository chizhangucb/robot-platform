"""deploy/compose.yaml (C11): the server, Postgres and Garage on one box, for a site with no cloud access.

Offline: reads the compose file as data, runs its embedded shell scripts with ``sh``, and builds the server's config
and stores from the environment compose gives it (no connection). ``docker compose config`` runs when the docker CLI
is here and is skipped, by name, when it is not. The stack itself runs in ``test_onprem_live.py``.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import urllib3  # noqa: F401  imported here, not in a test: its import probes IPv6 with a socket, which tests may not open
from deploy_kit import COMPOSE, DEPLOY, ROOT, SECRETS, compose, fresh_secrets, script, service_env, write_env

DIGEST = re.compile(r"^(?P<name>[a-z0-9./-]+):(?P<tag>[A-Za-z0-9._-]+)@sha256:[0-9a-f]{64}$")
#: where each pulled image comes from: Docker's official library, or the project's own published image
SOURCES = {"postgres": "postgres", "garage": "dxflrs/garage", "gateway": "nginx"}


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
    assert "environment" not in gw and "env_file" not in gw and "volumes" not in gw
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

def test_no_secret_has_a_default_or_a_value_in_the_file():
    text = COMPOSE.read_text(encoding="utf-8")
    for name in SECRETS:
        uses = re.findall(r"(?<!\$)\$\{" + name + r"([^}]*)\}", text)
        assert uses, f"{name} is never used"
        assert all(u.startswith(":?") for u in uses), f"{name} has a use that is not required (${{{name}:?...}})"
        assert re.search(rf"^\s*{name}\s*[:=]\s*[^$\s]", text, re.M) is None, f"{name} has a literal value"
    required = set(re.findall(r"\$\{([A-Z0-9_]+):\?", text))
    assert required == set(SECRETS), "only the secrets are required; everything else has a safe default"


def test_every_secret_reaches_its_service_only_through_the_env_file():
    env = fresh_secrets()
    assert service_env("postgres", env)["POSTGRES_PASSWORD"] == env["POSTGRES_PASSWORD"]
    g = service_env("garage", env)
    assert (g["GARAGE_RPC_SECRET"], g["GARAGE_DEFAULT_ACCESS_KEY"], g["GARAGE_DEFAULT_SECRET_KEY"]) == (
        env["GARAGE_RPC_SECRET"], env["GARAGE_ACCESS_KEY_ID"], env["GARAGE_SECRET_ACCESS_KEY"])
    srv = service_env("server", env)
    assert srv["RPLAT_PG_URL"] == f"postgresql://rplat:{env['POSTGRES_PASSWORD']}@postgres:5432/rplat"
    assert srv["RPLAT_S3_SECRET_ACCESS_KEY"] == env["GARAGE_SECRET_ACCESS_KEY"]
    for missing in SECRETS:
        with pytest.raises(KeyError, match=missing):
            service_env("server" if missing != "GARAGE_RPC_SECRET" else "garage",
                        {k: v for k, v in env.items() if k != missing})


def test_the_env_file_is_git_ignored_and_not_tracked():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a checkout")
    assert subprocess.run(["git", "check-ignore", "-q", "deploy/.env"], cwd=ROOT).returncode == 0
    tracked = subprocess.run(["git", "ls-files", "deploy"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert not [t for t in tracked if Path(t).name.startswith(".env")]


def _preflight(env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(["sh", "-c", script("preflight")], env={"PATH": os.environ["PATH"], **env},
                          capture_output=True, text=True, timeout=30)


def test_preflight_passes_fresh_secrets():
    r = _preflight(fresh_secrets())
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "preflight: secrets ok"


def _weak(case: str) -> tuple[dict[str, str], str]:
    env = fresh_secrets()
    if case.startswith("missing:"):
        name = case.split(":")[1]
        del env[name]
        return env, name
    name, value = {
        "short password": ("POSTGRES_PASSWORD", "a1b2c3d4e5f6g7h8"),
        "placeholder password": ("POSTGRES_PASSWORD", "changeme-1234567890abcdefgh"),
        "password with url characters": ("POSTGRES_PASSWORD", "a1b2c3d4e5f6g7h8i9j0k1l2@m3"),
        "low variety password": ("POSTGRES_PASSWORD", "ababababababababababababab"),
        "uppercase rpc secret": ("GARAGE_RPC_SECRET", env["GARAGE_RPC_SECRET"].upper()),
        "short rpc secret": ("GARAGE_RPC_SECRET", env["GARAGE_RPC_SECRET"][:32]),
        "repeated secret key": ("GARAGE_SECRET_ACCESS_KEY", "0" * 64),
        "key id without GK": ("GARAGE_ACCESS_KEY_ID", "AK" + env["GARAGE_ACCESS_KEY_ID"][2:]),
        "key id of zeros": ("GARAGE_ACCESS_KEY_ID", "GK" + "0" * 24),
        "secret key equal to rpc secret": ("GARAGE_SECRET_ACCESS_KEY", env["GARAGE_RPC_SECRET"]),
        "password with a line break": ("POSTGRES_PASSWORD", env["POSTGRES_PASSWORD"] + "\nx"),
        "rpc secret with a line break": ("GARAGE_RPC_SECRET", env["GARAGE_RPC_SECRET"] + "\n" + "z"),
        "key id with a line break": ("GARAGE_ACCESS_KEY_ID", env["GARAGE_ACCESS_KEY_ID"] + "\n"),
        "secret key with a line break": ("GARAGE_SECRET_ACCESS_KEY", "\n" + env["GARAGE_SECRET_ACCESS_KEY"]),
    }[case]
    env[name] = value
    return env, name


@pytest.mark.parametrize("case", [
    *(f"missing:{n}" for n in SECRETS), "short password", "placeholder password", "password with url characters",
    "low variety password", "uppercase rpc secret", "short rpc secret", "repeated secret key", "key id without GK",
    "key id of zeros", "secret key equal to rpc secret", "password with a line break", "rpc secret with a line break",
    "key id with a line break", "secret key with a line break"])
def test_preflight_refuses_a_weak_or_malformed_secret_by_name_without_printing_it(case):
    env, name = _weak(case)
    r = _preflight(env)
    assert r.returncode == 1, (case, r.stdout, r.stderr)
    assert f"preflight: {name}:" in r.stderr
    assert "preflight: refused" in r.stderr and "secrets ok" not in r.stdout
    for value in env.values():
        assert value not in r.stdout + r.stderr, "a secret's value was printed"


def test_every_other_service_waits_for_preflight():
    s = compose()["services"]
    for name in ("postgres", "garage"):
        assert s[name]["depends_on"]["preflight"] == {"condition": "service_completed_successfully"}
    assert s["server"]["depends_on"] == {"postgres": {"condition": "service_healthy"},
                                         "garage": {"condition": "service_healthy"}}
    assert s["station"]["depends_on"] == {"server": {"condition": "service_healthy"}}


# ---------- the server against the bundled services ----------

def test_server_login_fails_closed():
    from rplat.api.app import build_login

    env = service_env("server", fresh_secrets())
    assert (env["RPLAT_LOGIN"], env["RPLAT_ALLOW_FAKE_LOGIN"], env["RPLAT_ALLOW_FAKES"]) == ("", "0", "0")
    assert build_login(env) is None, "no login adapter: every route but health and sign-in answers 401"


@pytest.fixture
def server_env(monkeypatch, tmp_path):
    env = service_env("server", fresh_secrets())
    for k in list(os.environ):
        if k.startswith("RPLAT_"):
            monkeypatch.delenv(k)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)  # no rplat.yaml here: the server's config is its environment only
    return env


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


def compose_region() -> str:
    return tomllib.loads(script("garage"))["s3_api"]["s3_region"]


def test_station_server_yaml_is_a_sync_target(server_env, tmp_path):
    from rplat.store.sync import ServerSpec

    p = tmp_path / "server.yaml"
    p.write_text(script("server_yaml"), encoding="utf-8")
    spec = ServerSpec.load(p)  # reads the file, connects to nothing
    assert spec.label.startswith("postgres+s3 ")
    assert server_env["RPLAT_S3_SECRET_ACCESS_KEY"] not in p.read_text()


def test_station_and_server_reach_the_same_stores():
    env = fresh_secrets()
    srv, st = service_env("server", env), service_env("station", env)
    shared = {k for k in srv if k == "RPLAT_PG_URL" or k.startswith("RPLAT_S3_")}
    assert shared and all(srv[k] == st[k] for k in shared)
    assert st["RPLAT_HOME"] != srv["RPLAT_HOME"]
    assert compose()["services"]["station"]["profiles"] == ["demo"]


# ---------- Garage and Postgres ----------

def test_garage_runs_one_node_with_no_admin_api_and_no_telemetry():
    g = tomllib.loads(script("garage"))
    assert g["replication_factor"] == 1
    assert "admin" not in g and "rpc_secret" not in g
    assert not [k for k in g if "telemetry" in k or "otlp" in k or "trace" in k]
    assert compose_region() == service_env("server", fresh_secrets())["RPLAT_S3_REGION"]
    cmd = compose()["services"]["garage"]["command"]
    assert cmd == ["/garage", "server", "--single-node", "--default-bucket"]


def _migrate(tmp_path: Path, files: dict[str, str], fail_on: str = "") -> tuple[subprocess.CompletedProcess, list]:
    """Run the init script against ``files`` with a stub psql that logs each call (one line of args) and fails on
    the file named ``fail_on``."""
    mig, stub, log = tmp_path / "mig", tmp_path / "bin", tmp_path / "psql.log"
    mig.mkdir()
    stub.mkdir()
    for name, sql in files.items():
        (mig / name).write_text(sql)
    (stub / "psql").write_text('#!/bin/sh\necho "$*" >> "$PSQL_LOG"\n'
                               'case "$*" in *"$PSQL_FAIL"*) [ -n "$PSQL_FAIL" ] && exit 3;; esac\nexit 0\n')
    (stub / "psql").chmod(0o755)
    r = subprocess.run(["sh", "-c", script("migrate").replace("/rplat-migrations", str(mig))],
                       env={"PATH": f"{stub}:{os.environ['PATH']}", "POSTGRES_USER": "u", "POSTGRES_DB": "d",
                            "PSQL_LOG": str(log), "PSQL_FAIL": fail_on},
                       capture_output=True, text=True, timeout=30)
    return r, (log.read_text().splitlines() if log.exists() else [])


def test_postgres_mounts_the_repo_migrations():
    pg = compose()["services"]["postgres"]
    assert "../supabase/migrations:/rplat-migrations:ro" in pg["volumes"]
    assert sorted((ROOT / "supabase" / "migrations").glob("*.sql")), "no migrations to apply"
    assert "POSTGRES_HOST_AUTH_METHOD" not in pg["environment"], "never trust: every TCP login needs the password"


def test_each_migration_and_its_record_go_in_one_transaction_in_name_order(tmp_path):
    r, calls = _migrate(tmp_path, {"20261215000000_b.sql": "select 2;", "20261214000000_a.sql": "select 1;"})
    assert r.returncode == 0, r.stderr
    applied = [c for c in calls if " -f " in c]
    assert [c.split(" -f ")[1].split()[0].rsplit("/", 1)[1] for c in applied] == [
        "20261214000000_a.sql", "20261215000000_b.sql"]
    for c, name in zip(applied, ("20261214000000_a.sql", "20261215000000_b.sql")):
        assert "--single-transaction" in c and "ON_ERROR_STOP=1" in c
        assert f"insert into rplat_onprem_migrations (name) values ('{name}') on conflict do nothing" in c


def test_a_failed_migration_stops_the_rest_and_records_nothing_for_it(tmp_path):
    r, calls = _migrate(tmp_path, {"20261214000000_a.sql": "", "20261215000000_b.sql": "", "20261216000000_c.sql": ""},
                        fail_on="20261215000000_b.sql")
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
        assert name in text
    assert "openssl rand -hex" in text and "chmod 600" in text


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


def test_docker_compose_validates_the_file(tmp_path):
    env_file = write_env(tmp_path / "site.env", fresh_secrets())
    r = subprocess.run([*_docker_compose(), "--env-file", str(env_file), "--profile", "demo", "config", "-q"],
                       env=_clean_env(), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("missing", SECRETS)
def test_docker_compose_refuses_to_start_without_a_secret(tmp_path, missing):
    values = {k: v for k, v in fresh_secrets().items() if k != missing}
    env_file = write_env(tmp_path / "site.env", values)
    r = subprocess.run([*_docker_compose(), "--env-file", str(env_file), "config", "-q"],
                       env=_clean_env(), capture_output=True, text=True, timeout=60)
    assert r.returncode != 0
    assert f"required variable {missing} is missing a value" in r.stderr
    for v in values.values():
        assert v not in r.stderr
