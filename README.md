# rplat

Internal robot deployment platform. See `PLAN.md` for the build plan.

## Run the checks

CI runs these three commands. Run them before you push.

```
uv sync --frozen
uv run ruff check .
uv run pytest
```

- Python comes from `.python-version`.
- pytest blocks TCP and UDP sockets (`--disable-socket --allow-unix-socket` in `pyproject.toml`), so tests cannot reach outside services. Unix sockets are allowed.

