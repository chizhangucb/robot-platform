# Retention fences a raw session in the meta store before it deletes it

Every meta adapter (fake, SQLite, Postgres) refuses, inside the writer's own write, any record that depends on an id a retention fence names. The slot interface does not change: `put` and `update` raise `rplat.store.integrity.Fenced` (a `ValueError`) and store nothing.

## Why

A raw session is the one thing that cannot be remade (ADR 0007), so retention deletes one only when nothing references it. Round 1 of C05 had each writer (revision, held-out set, stats, export) store its record and then look for retention's `raw_session_deleting` event. Review found writers that never looked (a trial), a refused revision left stored and readable, and a shared blob key deleted while another session holding it gained a dependent. The defect class is "a writer that references raw data can land after retention's last look", and a per-writer check is one more thing every future writer must remember.

## What changes

- Retention writes `raw_session_deleting` for every session of a key group (all sessions sharing a blob key, transitively) before it deletes. The event names the session and every episode that reads it, captured or derived. While the event, or the `raw_session_deleted` it turns into, is stored, its ids are fenced (`fences` table in SQL, the same rows in the fake).
- The event also fences each blob key it deletes (`key:<key>`, with the session it belongs to): a session record that holds a fenced key is refused unless it is one of the sessions being deleted, so no session takes up a key whose bytes are going.
- On every `put` and `update`, a record that depends on a fenced id is refused in the same transaction as its write. SQLite checks after the record's own write, when it holds the database write lock; Postgres takes `LOCK TABLE fences IN SHARE MODE` first, which a fence write (ROW EXCLUSIVE) waits for. Of a fence and a new dependent, either the dependent is refused or it committed first and retention's recheck, run after the fence commits, sees it.
- Not dependents, never refused: the session itself, its streams, its captured episodes, events read from its file, and retention's own events, refusal logs and export rollbacks (`NOT_DEPENDENT_EVENTS`). Retention's `dependents` uses the same list.
- `raw_session_delete_cancelled` and `raw_session_delete_aborted` lift the fence. `raw_session_deleted` keeps it for good.
- Readers (`check_revision`, `use_problem`: the training view, stats, exports) refuse a revision that reads a session with a deleting or deleted event, so a revision stored before a fence is never served.
- A `raw_session_deleting` event left by a run that died is resolved by the next `retention apply`: aborted (session kept) if anything depends on it now, else the delete is finished.

## Consequences

- Offline sync (ADR 0003) that brings a record naming a deleted session is refused, not stored: the bytes it names are gone.
- A fence written by hand with only a session id fences only that id; readers still refuse revisions of that session.
- The episode index is not behind the fence. A session indexed with a key during its delete is found by the check after the delete and recorded as an error event (`raw_session_deleted_while_referenced`, `key_holder`).
- A deleted session's keys stay fenced: a new session cannot reuse the same blob key name.

## Considered Options

- Per-writer checks after the write (round 1): every writer must remember, and the record stays stored when it finds the event.
- Scanning `links` for fence events on every write: needs the event bodies, so a JSON read per write; a small table is an indexed lookup.
