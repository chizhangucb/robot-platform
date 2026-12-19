# rplat

Internal robot deployment platform. Read `PLAN.md` first: it is the build plan and the brief for every builder.

## Rules

- Commit only when asked.
- The repo is public. Never commit secrets, personal details, or names and places of people outside the project.
- Rules a machine can check live in `tests/rules/` (no em dashes, vendor SDK imports only under `rplat.adapters`, no secrets), not here.

## Running tests

- Run `uv run pytest` (or `uv run pytest -n auto`). Local runs use at most 4 xdist workers, even with `-n auto` or `-n 8` (`tests/worker_cap.py`); `-n 2` stays 2.
- CI (`GITHUB_ACTIONS` set) keeps its own runner settings and is not capped.
- Plain `uv run pytest` runs in one process, as before.

## Agent skills

### Tickets

All tickets live in Linear (team CHI, project Robot Platform). Follow the `ticket-flow` skill. Specs are written with the `plan` skill. See `docs/agents/issue-tracker.md`.
If you can't load the skill or reach Linear, don't file anywhere else: put the ask in your final report and the launcher files it.

### Domain docs

Single-context: `GLOSSARY.md` at the repo root and decisions under `docs/adr/`. See `docs/agents/domain.md`.
