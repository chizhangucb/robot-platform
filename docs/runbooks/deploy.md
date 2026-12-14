# Deploy runbook

One container serves the API. Railway builds the `Dockerfile` and checks `/health`.

## What runs

- `rplat serve --host 0.0.0.0 --port $PORT`
- `GET` and `HEAD` `/health` are open. Every other path needs a login token (bearer), else 401. The check runs before routing, so a logged-out caller gets 401 for any method (HEAD, OPTIONS, wrong method), trailing slash or encoded slash, whether or not the path exists. Slash redirects are off. A logged-in caller gets a route's own 404 and headers.
- The container runs as a non-root user (`rplat`) that owns `/data`. Base image and uv are pinned by digest; bump them on purpose.
- `rplat serve` trusts `X-Forwarded-*` headers (Railway's proxy), so any redirect keeps https.
- Storage is SQLite and a local folder under `/data` (`RPLAT_HOME`). No add-ons, no database, no volume.
  - Without a volume, data is lost on every redeploy. Fine for the skeleton. Do not rely on it.

## TEMPORARY: fake login

- The image sets `RPLAT_LOGIN=fake` and `RPLAT_ALLOW_FAKE_LOGIN=1`. This is the fake login adapter, kept in memory.
- It is there only so the login gate is wired. Nobody can sign in through it from outside (no route issues tokens), so every non-health path answers 401.
- Scope is the login slot only. Meta and blob are real adapters, and `allow_fakes` stays off.
- With `RPLAT_LOGIN` unset, no login is configured and everything but `/health` is 401.

## Switching to Supabase login (after A13, needs Chi)

A13 landed `rplat.adapters.login.supabase`. Switching the server to it is a step for Chi, since it puts project keys on Railway:

1. Apply `supabase/migrations/20261215000000_login.sql` to the project (agent keys table, row level security on every rplat table).
2. Railway variables: `RPLAT_LOGIN=supabase`, `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`.
3. Remove `RPLAT_LOGIN=fake` and `RPLAT_ALLOW_FAKE_LOGIN=1` from the `Dockerfile`.
4. Supabase Auth: email sign-ups on; the magic link mail template shows the code (`{{ .Token }}`), or people paste the whole link into `rplat login`.

Then `GET /me` with a signed-in token answers 200 and makes the caller's own workspace on first use.

## Local check

```
docker build -t rplat .
docker run --rm -p 8000:8000 rplat
curl -i localhost:8000/health        # 200
curl -i localhost:8000/anything      # 401
```

## Railway

Project `rplat`, service `rplat`, address `https://rplat-production.up.railway.app`. Settings live in `railway.toml` (Dockerfile build, `/health` check, restart on failure). Railway warns that `railway.toml` is deprecated in favor of `.railway/railway.ts`; it still built and deployed. Migrate later.

CLI, from the repo root (needs `railway login` done by a person):

```
railway init --name rplat            # one project
railway add --service rplat          # one service, no database
railway up --service rplat           # deploy the current checkout
railway domain --service rplat       # public address
```

Build from main. The CLI (5.44) cannot attach a GitHub repo to an existing service, so use the dashboard. Do it after the F09 PR merges, since main has no Dockerfile before that:

1. Project `rplat`, service `rplat`, Settings, Source, Connect Repo: `chizhangucb/robot-platform`.
2. Branch: `main`. Turn on automatic deploys.
3. Settings, Networking, Generate Domain.
4. Leave Variables empty. Do not add add-ons or volumes.

Spend: set a usage limit in Railway, Settings, Usage, before relying on this. Chi owns that setting.

## Check a deploy

```
curl -i https://<address>/health     # 200 {"status":"ok"}
curl -i https://<address>/anything   # 401
```
