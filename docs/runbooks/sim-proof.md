# Sim proof runbook

How to show the build is sim-proven (`docs/status.md`): the whole suite and the demo, from a fresh clone, with the
network off. An agent may run all of it; nothing here moves a real arm, uses a key or costs money.

## 1. A fresh clone with the network off

macOS: run everything inside a sandbox that refuses every outbound connection except to this machine (the tests'
own servers listen on 127.0.0.1) and unix sockets. `/bin/ps` runs outside the sandbox: it is setuid, a sandbox
cannot run it, and the local compute adapter reads the process list with it to know a job has ended (without it
every training job waits out its time cap and fails).

```
NONET='(version 1)(allow default)(deny network-outbound)(allow network-outbound (remote ip "localhost:*"))(allow network-outbound (remote unix-socket))(allow process-exec (literal "/bin/ps") (with no-sandbox))'
sandbox-exec -p "$NONET" curl -sS -m 5 https://pypi.org/simple/ -o /dev/null   # must fail: proves the sandbox
git clone --branch <branch> <path or url of the repo> /tmp/rplat-proof && cd /tmp/rplat-proof
sandbox-exec -p "$NONET" uv sync --frozen --offline   # from uv's cache: a package not in it fails here, by name
```

Linux: `unshare -rn` (a user namespace with only a loopback device) in place of `sandbox-exec -p "$NONET"`.

## 2. The suite

```
uptime
sandbox-exec -p "$NONET" uv run pytest -m "not timing" -n 6 --dist worksteal
sandbox-exec -p "$NONET" uv run pytest -m timing
uptime
```

Together these are exactly `uv run pytest` (every test, slow ones included), split as CI splits it: the `timing`
tests assert on wall time and must not share the CPU, so they run serially, and only at a load average under 8 (a
busy Mac fails them for the wrong reason). Note the time and the load before and after each.

Parts on their own: `uv run pytest tests/e2e/test_v2.py` (the v2 stage test), `uv run python
tests/faults/fault_table.py run` (the fault-injection pass; a skipped test fails it), `uv run pytest -m slow` (what
CI runs nightly).

## 3. The demo

```
RPLAT_HOME="$(mktemp -d)/config-home" sandbox-exec -p "$NONET" uv run rplat demo --home "$(mktemp -d)/demo" --json
```

Always a throwaway home, never `~/.rplat`. Pass: exit 0, the round promoted, `wall_seconds` reported.

## 4. The deployed app shows the same build

Only after a merge to `main` (every push to `main` deploys, `docs/runbooks/deploy.md`):

```
curl -s https://<deployed host>/health          # {"status": "ok", "build": "<sha>"}
git rev-parse origin/main
```

Pass: `build` is the `main` commit, or the one before it while Railway still deploys. `unknown` means the deploy
did not pass its commit (`RAILWAY_GIT_COMMIT_SHA` or `RPLAT_BUILD`). This needs no account; changing the deploy does,
and is Chi's.
