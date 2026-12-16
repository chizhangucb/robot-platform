# rplat

Internal robot deployment platform. See `PLAN.md` for the build plan.

## Try it: `rplat demo`

The whole v0 loop on a simulated station, offline. No network, account or key.

```
uv sync
uv run rplat demo
```

- It makes a fresh home under `<home>/demos/` (or `--home DIR`, a new or empty directory) and runs on `sim6` in sim time. A few minutes on a laptop.
- First a starting point: a few takes with the simulated leader arm and a deliberately weak checkpoint, promoted as the station's first default. The demo says so: it is the baseline the round has to beat.
- Then one round, the same code as `rplat round`: baseline, collect, gate, revise, train, compare, advisor verdict, promote.
- It ends with the comparison report (rates, the difference with its interval) and the promoted checkpoint. Exit 0 only if the gain was confirmed and promoted.
- Every number in the report names the record it was read from. Open where it came from with `RPLAT_HOME=<demo home> uv run rplat lineage <id>`.

## See it in a browser: `rplat web`

The web app on your own machine, over the demo's home. No account, no email, no setup.

```
uv run rplat demo --home ~/rplat-demo
uv run rplat web --home ~/rplat-demo --allow-fakes
```

- Open `http://127.0.0.1:8765/web`, type any email, and paste the code `rplat web` prints in its terminal. Nothing is emailed.
- Whoever runs the command owns the home. An email's first sign-in adds it to the home's local workspace as Admin, Engineer and Operator of its simulated stations, and nowhere else. That happens once per email, ever: an email that is already a member there (invited, or signed in another way), or was removed, or got the grant before, signs in with what it already holds, and the page and terminal say why.
- `--allow-fakes` lets the Collect screen run `sim6` from this server. Leave it off to only look.
- This machine only: it binds `127.0.0.1` (`--host ::1` also works; any other address is refused) and answers only requests to that address. `--port` changes the port. `--home` defaults to `$RPLAT_HOME`.
- Sign-ins live in memory: stopping `rplat web` signs everyone out. `rplat serve` never offers this sign-in.

## One round on a station

```
uv run rplat round --station sim6 --member mem_...
```

- Needs a promoted checkpoint on the station (the baseline). `rplat promote` makes one, or run the demo.
- Compares pair by pair and stops at the comparison's first decision, so the decision and the interval come from the same pairs.
- Promotes the candidate only when the comparison says it is better, is not exploratory and its interval is above zero.
- Exit 0 finished (promoted or not, the report says which), 1 stopped part way (recorded as stopped), 2 refused before anything ran, 130 interrupted. A stopped or interrupted round says how its end is recorded, or that it could not be recorded.

## Run the checks

CI runs these three commands. Run them before you push.

```
uv sync --frozen
uv run ruff check .
uv run pytest
```

- Python comes from `.python-version`.
- The timing shards (`timing-1`, `timing-2`) run on every push to main, on a PR that has the `timing` label, and on a PR that changes a risky path. Risky is derived, not hand listed: every `rplat` module that a timing test module or a `conftest.py` imports, directly or through other modules (modules loaded by name, like CLI subcommands and adapters, included), the kits and helpers under `tests/` they import, plus `pyproject.toml`, `uv.lock`, `.python-version`, `.github/workflows` and the CI scripts. `tests/rules/timing_paths.py` computes it at CI time; the `changes` job prints each matched path and why. Other PRs skip the timing shards, and every other test still runs.
- Adding or removing the `timing` label starts a run that enforces it. A label event for any other label starts a run that skips every job and reports no `ci` result, so it cannot replace the real run's verdict. The required `ci` check never skips: it fails on any failed or cancelled job, needs both timing shards to pass when timing is required and accepts them skipped only when it is not (`tests/rules/ci_gate.py`).
- To retry a CI run that failed, rerun only its failed jobs: `gh run rerun <run-id> --failed`. A whole-run rerun repeats every shard, which bills several times the minutes (CHI-1138).
- pytest blocks TCP and UDP sockets (`--disable-socket --allow-unix-socket` in `pyproject.toml`), so tests cannot reach outside services. Unix sockets are allowed.
- Timing tests that guard the loop or stop budget get one retry on CI only, in a fresh process (`tests/perf_retry.py`): loop lateness modules (marked `loop_perf`) and the listed tests whose limit protects a control tick or a stop (marked `stop_budget_perf`). The 2 vCPU hosted runners' own daemons sometimes take a whole core for a few hundred ms, and ticks in that window land a full period late (CHI-1093). A real regression fails both attempts. Limits and slack are unchanged, there is no retry locally, and the CI log prints both attempts under "timing perf retries". `tests/rules/test_loop_perf_retry.py` requires `loop_perf` on every module that asserts loop lateness against `LIMIT_MS`, keeps `stop_budget_perf` to its listed tests, and allows neither anywhere else.
