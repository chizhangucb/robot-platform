# Cell tool server: agents get a fixed verb set at R0 to R2, on their own logged channel

Status: accepted (C06, CHI-940).

## Context

C06 puts a planner behind each cell and lets agents (an LLM agent, a script, an operator's assistant) reach the cell through MCP. ADR 0005 says agents never hold a station, never get a start token and are never Admin. ADR 0010 left "permission levels R0 to R2 for agent keys (C06)" open, to be added by C06 with its own ADR. The schema is frozen (`SCHEMA_VERSION`), so a new field on `Member` or a new record type would be a frozen contract change.

## Decision

1. **A fixed, versioned verb set.** The server serves `cell_status_v1`, `list_skills_v1` (R0), `plan_task_v1` (R1), `run_task_v1` and `run_skill_v1` (R2). Nothing else of the station is reachable through it. A name it does not serve, another version of a served tool included, is refused naming the tools it does serve. A changed tool is a new name (`_v2`) next to the old one, never an edit in place.
2. **Levels.** `R0` observe (no effect anywhere), `R1` plan (the planner's plan, checked against the skills; nothing moves), `R2` act (a plan or one skill runs as one recorded episode, every command through System 0). Each level includes the ones below. R2 runs only on a simulated station: the cell refuses a real robot whatever the key says, since agents never start real motion (ADR 0005).
3. **Keys live with the cell, not in the schema.** A key is `rplat_ak_<id>.<secret>` for one station of one workspace at one level. The cell keeps the secret's SHA-256 in `<home>/agent/keys.json` (mode 0600, replaced whole under a lock, read again whenever it changes, so a revoke takes effect on the next call). Issuing and revoking write `agent_key_issued` and `agent_key_revoked` events, never the secret. A file that is missing, unreadable, malformed, or readable by others refuses every key. No schema change.
4. **Every call is logged first.** An `agent_call` event (tool, key id or a fingerprint of a bad key, level, args, channel) is written before the call runs; a call whose event cannot be written is refused and does nothing. An `agent_call_end` event records the answer: ok, refused or failed, the reason, the duration, and the session and episode a run made. Refused calls are logged like any other. `rplat agent calls` reads the log.
5. **The planner is never trusted.** A plan, from any tier, is checked against the cell's skills (each skill exists, its args are exactly its params, a fresh skills instance accepts each start) and refused whole when any step fails. A run records control source `planner`, names its planner config on the episode and in a `planner_load` event, and names no checkpoint (ADR 0011). A skill an agent chose itself (`run_skill_v1`) runs under a planner config with adapter `agent` and the key id, so the episode says who planned it. The outcome is the station's own success signal.
6. **One run at a time per cell.** A second R2 call while one runs is refused as busy, never queued.
7. **Transports.** stdio (one client owns the pipe; the key is the serving process's `RPLAT_AGENT_KEY`) and streamable HTTP on a loopback address only (each request brings `Authorization: Bearer <key>`). No TLS is built, so a non-loopback host is refused.
8. **Planner tiers** are planner slot adapters: `none` (every skill in order, or a fixed sequence), `rule` (skills by the words of the instruction), `fake_llm` (tests), `local_vlm` (an OpenAI-compatible endpoint on the site's own machine, needs `RPLAT_LOCAL_VLM_URL`) and `frontier` (Claude through the Anthropic API, needs `ANTHROPIC_API_KEY`). A tier whose key is absent is unavailable, by the name of the key. Switching planner is config (`--planner` or the `planner` slot) plus `rplat agent compare`, which runs a frozen paired plan over two planner configs.

## Consequences

- Cell keys are not yet tied to the shared server's agent members (ADR 0012's `add_agent`): a cell trusts its own key file. Binding the two (a level on an agent member, checked by the server) needs a schema field: open for Chi.
- The log is the platform's event store, so a cell's calls sync like any other event.
- The frontier and local VLM tiers are built and tested with stand-ins only; a live run needs a key and Chi's go-ahead.
