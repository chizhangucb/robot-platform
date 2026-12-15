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

## One round on a station

```
uv run rplat round --station sim6 --member mem_...
```

- Needs a promoted checkpoint on the station (the baseline). `rplat promote` makes one, or run the demo.
- Promotes the candidate only when the comparison says it is better and is not exploratory.
- Exit 0 finished (promoted or not, the report says which), 1 stopped part way (recorded as stopped), 2 refused before anything ran.

## Run the checks

CI runs these three commands. Run them before you push.

```
uv sync --frozen
uv run ruff check .
uv run pytest
```

- Python comes from `.python-version`.
- pytest blocks TCP and UDP sockets (`--disable-socket --allow-unix-socket` in `pyproject.toml`), so tests cannot reach outside services. Unix sockets are allowed.
