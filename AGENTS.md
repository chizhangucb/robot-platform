# rplat

Internal robot deployment platform. Read `PLAN.md` first: it is the build plan and the brief for every builder.

## Rules

- No em dashes anywhere, in code, docs or commit messages.
- Commit only when asked.
- Nothing outside `rplat.adapters` imports a vendor SDK.
- The repo is private. Never make it public.

## Agent skills

### Issue tracker

Specs and issues live in GitHub Issues (`gh`). Status lives in Linear, project Robot Platform, one ticket per PR. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` at the repo root and decisions under `docs/adr/`. See `docs/agents/domain.md`.
