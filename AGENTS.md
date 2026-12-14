# rplat

Internal robot deployment platform. Read `PLAN.md` first: it is the build plan and the brief for every builder.

## Rules

- Commit only when asked.
- The repo is private. Never make it public.
- Rules a machine can check live in `tests/rules/` (no em dashes, vendor SDK imports only under `rplat.adapters`, no secrets), not here.

## Agent skills

### Issue tracker

Specs and issues live in GitHub Issues (`gh`). Status lives in Linear, project Robot Platform, one ticket per PR. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` at the repo root and decisions under `docs/adr/`. See `docs/agents/domain.md`.
