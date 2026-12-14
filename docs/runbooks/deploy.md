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

Build from main. Hooked up 2026-12-14: every push to `main` deploys service `rplat` in production. To redo it (new project, or the link was removed):

1. A person gives Railway's GitHub app access to the repo: GitHub, Settings, Applications, Railway, Configure, account `chizhangucb` (not `not-so-fat`), Repository access, Only select repositories, add `robot-platform`, Save. Until then the next step fails with "User does not have access to the repo". The repo stays private.
2. Connect the repo. The CLI (5.44) has no command for this, but Railway's API accepts the CLI's own sign-in. One call sets the repo and branch `main`, turns on automatic deploys, and starts a deploy. Read the token from `~/.railway/config.json` (`user.accessToken`) into a variable; never print it.

   ```
   curl -s https://backboard.railway.com/graphql/v2 \
     -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
     --data-binary '{"query":"mutation { serviceConnect(id:\"<service id>\", input:{repo:\"chizhangucb/robot-platform\", branch:\"main\"}) { id } }"}'
   ```

   `railway status` shows the service id. Fallback: the dashboard, project `rplat`, service `rplat`, Settings, Source, Connect Repo, then branch `main` with automatic deploys on.
3. Domain: keep the existing `rplat-production.up.railway.app`. Only if the service has none, run `railway domain --service rplat` (or Settings, Networking, Generate Domain). A service gets one Railway domain; with one already there, `railway domain` just shows it.
4. Leave Variables empty. Do not add add-ons or volumes.

Run CLI commands for this from a scratch folder after `railway link -p rplat -e production`, not inside the repo.

Spend: the workspace has a compute hard limit of $50 and an email alert at $25 (Railway, Usage, set 2026-12-14). The hard limit stops every service in every project in the workspace. Chi owns that setting.

## Check a deploy

```
curl -i https://<address>/health     # 200 {"status":"ok"}
curl -i https://<address>/anything   # 401
```
