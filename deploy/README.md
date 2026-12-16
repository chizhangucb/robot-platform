# rplat on one box (on-prem)

`deploy/compose.yaml` runs the whole platform on one machine, for a site with no cloud access:

- **server**: `rplat serve`, built from the repo's `Dockerfile` plus the `postgres` extra. Records in Postgres, files in Garage.
- **postgres**: Postgres 17 (`postgres:17.12-alpine3.25`, Docker's official image). On first start it applies `supabase/migrations`, each file in one transaction, so the schema is the shared server's.
- **garage**: [Garage](https://garagehq.deuxfleurs.fr) v2.6.0 (`dxflrs/garage`, the project's own image), an S3-compatible store in one process. MinIO no longer publishes community images, so it is not used.
- **gateway**: nginx (`nginx:1.30.9-alpine3.24`, Docker's official image) as a plain TCP relay from the published port to the server. No secret, no rplat code.
- **preflight**: checks the secrets, then exits. Nothing else starts unless it passes.
- **station** (only with `--profile demo`): a simulated `sim6` station that runs a session and syncs it into the server's stores.

Every pulled image is pinned by version and digest. Sizes as pulled: Postgres 118 MB, Garage 27 MB, nginx 29 MB, the rplat image 470 MB (built here). About 0.65 GB in all.

## Networks

- `backend` is `internal`: no route out, no DNS for outside names. The server, Postgres, Garage and the demo station live only there.
- Docker cannot publish a port from an internal network, and a network that can publish one can also route out. So `edge` (a normal network) holds one container, `gateway`, which relays the published port to the server. It has a route out while the box has one; it holds no secret and runs nothing but the relay. The live test takes it off `edge` to show nothing else needs one.
- Nothing in the stack calls out: no cloud login, no Garage admin API, no telemetry.
- The server sees every request as coming from the gateway's address.

## Secrets

Secrets live in `deploy/.env`, which compose reads by itself. It is git-ignored: never commit it, never paste it.

| Variable | What it is | Make it with |
| --- | --- | --- |
| `POSTGRES_PASSWORD` | the `rplat` database user's password | `openssl rand -hex 24` |
| `GARAGE_RPC_SECRET` | Garage's internal network key | `openssl rand -hex 32` |
| `GARAGE_ACCESS_KEY_ID` | the S3 key id rplat uses (an id, like an AWS access key id: Garage logs it when it makes the key, and `garage bucket info` shows it) | `GK` followed by `openssl rand -hex 12` |
| `GARAGE_SECRET_ACCESS_KEY` | the S3 secret rplat uses | `openssl rand -hex 32` |

Make all four at once, from the repo root:

```sh
umask 077
{
  echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
  echo "GARAGE_RPC_SECRET=$(openssl rand -hex 32)"
  echo "GARAGE_ACCESS_KEY_ID=GK$(openssl rand -hex 12)"
  echo "GARAGE_SECRET_ACCESS_KEY=$(openssl rand -hex 32)"
} > deploy/.env
chmod 600 deploy/.env
```

There are no default credentials. The stack refuses to start:

- when any of the four is unset or empty (compose stops before anything runs and names the variable), or
- when `preflight` finds one too short, malformed (wrong length, not lowercase hex, a key id not `GK` plus 24 hex), low in variety, a placeholder (`changeme`, `password`, ...), or the S3 secret equal to the RPC secret. It names the variable, never its value.

Keep a copy of `deploy/.env` somewhere safe. Postgres takes its password only on the first start (an empty volume); a later change to `POSTGRES_PASSWORD` does not change it, and the server then cannot connect.

Optional, not secret:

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
docker save rplat-onprem:local rplat-onprem-base:local \
  postgres:17.12-alpine3.25 dxflrs/garage:v2.6.0 nginx:1.30.9-alpine3.24 | gzip > rplat-onprem-images.tar.gz
# on the site box:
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

The `rplat` database user is Postgres's superuser in this file, so publish Postgres only to a network you trust. On `edge`, Postgres and Garage also get a route out while the box has one.

## Upgrade

Postgres applies `supabase/migrations` by itself only on the first start. Each file goes in one transaction with its row in `rplat_onprem_migrations`, and Postgres reports healthy only when every file in `supabase/migrations` has its row, so the server never starts on a half-made schema. After an upgrade that brings a new migration file, Postgres stays unhealthy (`docker inspect` names the file) until you apply it:

```sh
docker compose build
docker compose up -d postgres
docker compose exec postgres /docker-entrypoint-initdb.d/10-rplat-migrations.sh   # safe to run twice
docker compose up -d --wait
```

## Stop, keep, remove

```sh
docker compose down        # stops; the data stays in the volumes
docker compose down -v     # stops and deletes this project's volumes: every record and file
```

`-v` removes only this project's volumes (`rplat-onprem_*`). Never use `docker system prune` on a shared box.

## Tests

- `uv run pytest tests/deploy`: checks the file offline, runs `preflight` against good and bad secrets, and runs `docker compose config` when docker is installed.
- `RPLAT_DEPLOY_LIVE=1 uv run pytest tests/deploy/test_onprem_live.py -s --force-enable-socket`: builds, starts the stack, takes the gateway off `edge` so nothing in the stack has a route out, shows a container cannot reach the internet, runs the demo, and removes everything it made. Fails if compose up to healthy takes over 60 s.
