# Deploy runbook

One container serves the API. Railway builds the `Dockerfile` and checks `/health`.

## What runs

- `rplat serve --host 0.0.0.0 --port $PORT`
- `GET` and `HEAD` `/health` are open, and so are the web app's sign-in pages (`/web/login`, `/web/login/code`, `/web/login/link`, `/web/logout`, `/web/app.css`). Every other path needs a login token (a bearer header, or the web app's session cookie), else 401. The check runs before routing, so a logged-out caller gets 401 for any method (HEAD, OPTIONS, wrong method), trailing slash or encoded slash, whether or not the path exists. Slash redirects are off. A logged-in caller gets a route's own 404 and headers.
- The container runs as root for now: a Railway volume mounts root-owned, so `RAILWAY_RUN_UID=0` is set. The `Dockerfile` still makes a non-root `rplat` user; going back to it is CHI-1085. Base image and uv are pinned by digest; bump them on purpose.
- `rplat serve` trusts `X-Forwarded-*` headers (Railway's proxy), so any redirect keeps https.
- Storage is SQLite and a local folder on the Railway volume `rplat-volume` (5 GB, mounted at `/data`). `RPLAT_HOME=/data/demohome`, the demo home, made by hand over `railway ssh` (a seed command is CHI-1085). Data survives redeploys.

## Login: Supabase (live since 2026-12-16)

The server signs people in with `rplat.adapters.login.supabase`. Railway variables (values live in Railway only, never in the repo):

- `RPLAT_LOGIN=supabase`, `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`
- `RPLAT_HOME=/data/demohome`, `RAILWAY_RUN_UID=0`, `RPLAT_NO_GL`

The `Dockerfile` still sets `RPLAT_LOGIN=fake` and `RPLAT_ALLOW_FAKE_LOGIN=1`; Railway's `RPLAT_LOGIN=supabase` overrides them. Taking them out is CHI-1085.

Supabase project settings:

- `supabase/migrations/20261215000000_login.sql` applied (agent keys table, row level security on every rplat table).
- Auth, URL configuration: site URL `https://rplat-production.up.railway.app/web/login`, redirect allow list that host plus `/**`.
- Email sign-ups on. The free plan allows no custom email template, so the mail is Supabase's default magic link (`{{ .ConfirmationURL }}`), with no code in it.
- The free plan sends 2 sign-in mails an hour, for the whole project. Past that, Supabase answers 429 and the sign-in page says "The sign-in email limit is reached, try again later." (HTTP 503: the server cannot do it now, through no fault of the browser asking). Supabase down says "Sign-in is unavailable right now". `rplat login` prints the same reason on one line. Custom SMTP or the paid plan lifts the limit.

How signing in by email works in a browser:

1. Sign-in page, "Email me a code": the server asks Supabase to mail the person (`/auth/v1/otp`). The page then asks for the code or link.
2. Clicking the link in the mail opens Supabase's `/auth/v1/verify`, which signs the person in and redirects to the site URL, `/web/login`, with the session in the fragment: `#access_token=...&refresh_token=...&type=magiclink`, or `#error=...&error_description=...` for a used or expired link.
3. The sign-in page's one inline script clears the fragment from the address bar (`history.replaceState`) and posts the access token in a same-site form to `/web/login/link`. A post from another site is refused (403), as on every sign-in form.
4. `/web/login/link` asks Supabase about the token now (`verify_fresh`, the same check as any bearer token past the cache): a token of another project, a revoked or an expired one, or an agent key, is refused with the sign-in page and a 401. A person's token becomes the same HttpOnly, SameSite=Lax session cookie the code form sets, for as long as the token lives, and the browser goes to `/web`. A first sign-in makes the person's own workspace.
5. `#error=...` is shown on the sign-in page as text: ask for a new link.

Pasting the link (or a code, if a template ever shows one) into "Code or link" still works, in the browser and in `rplat login`. The refresh token is not used: when the access token expires (an hour), sign in again.

Check: `GET /me` with a signed-in token answers 200 and makes the caller's own workspace on first use.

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
4. Variables and the volume: as in "Login: Supabase" above. No add-ons.

Run CLI commands for this from a scratch folder after `railway link -p rplat -e production`, not inside the repo.

Spend: the workspace has a compute hard limit of $50 and an email alert at $25 (Railway, Usage, set 2026-12-14). The hard limit stops every service in every project in the workspace. Chi owns that setting.

## Check a deploy

```
curl -i https://<address>/health     # 200 {"status":"ok"}
curl -i https://<address>/anything   # 401
```
