# rplat on one box (on-prem)

`deploy/compose.yaml` runs the whole platform on one machine, for a site with no cloud access:

- **server**: `rplat serve`, built from the repo's `Dockerfile` plus the `postgres` extra. Records in Postgres, files in Garage.
- **postgres**: Postgres 17 (`postgres:17.12-alpine3.25`, Docker's official image). On first start it applies `supabase/migrations`, each file in one transaction, so the schema is the shared server's.
- **garage**: [Garage](https://garagehq.deuxfleurs.fr) v2.6.0, an S3-compatible store in one process. MinIO no longer publishes community images, so it is not used. Its binary comes from `dxflrs/garage` (the project's own image) and runs on the same pinned alpine image as the gateway, because Garage's image has no shell and Garage takes its S3 key only from its environment: a two-line start script reads the key from its secret files and hands it to Garage's process only.
- **gateway**: nginx (`nginx:1.30.9-alpine3.24`, Docker's official image) as a plain TCP relay from the published port to the server. No secret, no rplat code.
- **preflight**: checks the secrets, then exits. Nothing else starts unless it passes.
- **station** (only with `--profile demo`): a simulated `sim6` station that runs a session and syncs it into the server's stores.

Every pulled image is pinned by version and digest. Sizes as pulled: Postgres 118 MB, Garage 27 MB, nginx 29 MB, the rplat image 470 MB (built here). About 0.65 GB in all. The Garage image built here (`rplat-onprem-garage:local`) adds no new layer beyond those two.

## Networks

- `backend` is `internal`: no route out, no DNS for outside names. The server, Postgres, Garage and the demo station live only there.
- Docker cannot publish a port from an internal network, and a network that can publish one can also route out. So `edge` (a normal network) holds one container, `gateway`, which relays the published port to the server. It has a route out while the box has one; it holds no secret and runs nothing but the relay. The live test takes it off `edge` to show nothing else needs one.
- Nothing in the stack calls out: no cloud login, no Garage admin API, no telemetry.
- The server sees every request as coming from the gateway's address.

## Secrets

Each secret is a file in `deploy/secrets/`, one line each. The folder is git-ignored and kept out of every image build (`.dockerignore`): never commit it, never paste it. Compose hands each file only to the containers that need it, read-only at `/run/secrets/<name>`. No secret value is in `compose.yaml`, in any container's environment, labels or command, or in `docker compose config` and `docker inspect`: those show only the files' paths. The files are read raw, so a `$` or a quote in one is never expanded.

| File | What it is | Make it with |
| --- | --- | --- |
| `deploy/secrets/postgres_password` | the `rplat` database user's password | `openssl rand -hex 24` |
| `deploy/secrets/garage_rpc_secret` | Garage's internal network key | `openssl rand -hex 32` |
| `deploy/secrets/s3_access_key_id` | the S3 key id rplat uses | `GK` followed by `openssl rand -hex 12` |
| `deploy/secrets/s3_secret_access_key` | the S3 secret rplat uses | `openssl rand -hex 32` |

Make all four at once, from the repo root:

```sh
umask 077
mkdir -p deploy/secrets
openssl rand -hex 24 > deploy/secrets/postgres_password
openssl rand -hex 32 > deploy/secrets/garage_rpc_secret
echo "GK$(openssl rand -hex 12)" > deploy/secrets/s3_access_key_id
openssl rand -hex 32 > deploy/secrets/s3_secret_access_key
chmod 700 deploy/secrets
chmod 400 deploy/secrets/*
```

On Linux the files keep their owner inside the containers (compose ignores a secret's `uid` and `mode` outside swarm). Postgres and Garage read theirs as root, but `preflight`, the server and the demo station run as the rplat image's user, uid 10001. So give the files to that user (Docker Desktop on a Mac needs no such step):

```sh
sudo chown 10001:10001 deploy/secrets/*
```

There are no default credentials. `preflight` runs first and nothing else starts unless it passes. It refuses a secret file that is:

- missing, a folder, unreadable by uid 10001, or readable or writable by group or others (`chmod 400` it),
- not one line (a second line, a carriage return, a NUL; one trailing line break is fine), or empty,
- too short, malformed (wrong length, not lowercase hex, a key id not `GK` plus 24 hex, a password with anything but `A-Z a-z 0-9 _ -`), low in variety, a placeholder (`changeme`, `password`, ...), or an S3 secret equal to the RPC secret.

It names the file, never its value. A missing file also stops Docker from creating the container that needs it.

Keep a copy of `deploy/secrets/` somewhere safe. Postgres takes its password only on the first start (an empty volume); a later change to `postgres_password` does not change it, and the server then cannot connect.

`RPLAT_SECRETS_DIR` names another folder for the four files (the tests use it); by default it is `deploy/secrets`.

Optional settings, none of them secret, go in `deploy/.env` (git-ignored, read by compose by itself) or the environment:

- `RPLAT_BIND` (default `127.0.0.1`): the address the server's port listens on. `0.0.0.0` to serve the LAN.
- `RPLAT_PORT` (default `8000`).
- `RPLAT_QUOTA_BYTES`: the storage cap on the server's files. Unset, it is 8 GB, rplat's default for an S3 store.
- `RPLAT_DEMO_EPISODES` (default `3`): episodes the demo station runs.

## Start

From `deploy/`:

```sh
docker compose build                 # once, needs the network (base images and Python packages)
docker compose up -d --wait          # returns when Postgres, Garage and the server are healthy
curl -s http://127.0.0.1:8000/health # {"status":"ok"}
```

A site with no network at all: build on a machine with one, then move the images.

```sh
docker save rplat-onprem:local rplat-onprem-base:local rplat-onprem-garage:local \
  postgres:17.12-alpine3.25 nginx:1.30.9-alpine3.24 | gzip > rplat-onprem-images.tar.gz
# on the site box (make deploy/secrets there first, as above):
gunzip -c rplat-onprem-images.tar.gz | docker load
docker compose up -d --wait --no-build
```

## The demo

```sh
docker compose --profile demo run --rm station
```

It runs `rplat agent run --server /etc/rplat/server.yaml --station sim6 --policy scripted`, which records a session, syncs its records into Postgres and its files into Garage, then `rplat agent verify`, which reads both back. Pass: `0 differ; 0 not synced`, exit 0.

## Login

No login adapter ships for a site with no cloud: the only real one is Supabase, a cloud service, and the fake one is for tests. So the server answers `/health` and the sign-in pages, and 401 for everything else. An on-prem login adapter is follow-up work.

## Stations on other machines

`rplat agent run` syncs straight into the server's Postgres and S3 store, not through the server's port. In this file those two are on `backend` only, so only the demo station can reach them. To sync from stations on the LAN, publish them with a `deploy/compose.override.yaml` (compose reads it by itself) and give the stations a `server.yaml` that points at this box:

```yaml
services:
  postgres:
    networks: [backend, edge]
    ports: ["${RPLAT_BIND:-127.0.0.1}:5432:5432"]
  garage:
    networks: [backend, edge]
    ports: ["${RPLAT_BIND:-127.0.0.1}:3900:3900"]
```

Those stations read the same secrets from files: `RPLAT_PG_URL=postgresql://rplat@<this box>:5432/rplat` with `RPLAT_PG_PASSWORD_FILE`, and `RPLAT_S3_ACCESS_KEY_ID_FILE` and `RPLAT_S3_SECRET_ACCESS_KEY_FILE`, each the path of a copy of the file here (or the plain variables, without `_FILE`).

The `rplat` database user is Postgres's superuser in this file, so publish Postgres only to a network you trust. On `edge`, Postgres and Garage also get a route out while the box has one.

## Upgrade

Postgres applies `supabase/migrations` by itself only on the first start. Each file goes in one transaction with its row in `rplat_onprem_migrations`, and Postgres reports healthy only when every file in `supabase/migrations` has its row, so the server never starts on a half-made schema. After an upgrade that brings a new migration file, Postgres stays unhealthy (`docker inspect` names the file) until you apply it:

```sh
docker compose build
docker compose up -d postgres
docker compose exec postgres /docker-entrypoint-initdb.d/10-rplat-migrations.sh   # safe to run twice
docker compose up -d --wait
```

Postgres re-checks its health every 15 s, so the last `up -d --wait` can fail once if it runs before Postgres has seen the new rows: wait a few seconds and retry it.

The script applies every file again each time; a recorded file's own SQL runs again too, and only its row is skipped. So every migration in `supabase/migrations` must stay idempotent (`create ... if not exists`, `alter ... add column if not exists`, `on conflict do nothing`), as the files there are today.

## Stop, keep, remove

```sh
docker compose down        # stops; the data stays in the volumes
docker compose down -v     # stops and deletes this project's volumes: every record and file
```

`-v` removes only this project's volumes (`rplat-onprem_*`). Never use `docker system prune` on a shared box.

## Tests

- `uv run pytest tests/deploy`: checks the file offline, runs `preflight` against good and bad secret files, checks that no service has a secret in its environment, and runs `docker compose config` (and checks it shows no secret value) when docker is installed.
- `RPLAT_DEPLOY_LIVE=1 uv run pytest tests/deploy/test_onprem_live.py -s --force-enable-socket`: builds, starts the stack, checks that no secret value shows in `docker compose config`, `docker inspect`, the logs or the images, takes the gateway off `edge` so nothing in the stack has a route out, shows a container cannot reach the internet, runs the demo, and removes everything it made. Fails if compose up to healthy takes over 60 s.
