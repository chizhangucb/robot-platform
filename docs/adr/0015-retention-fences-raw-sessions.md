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
- A `raw_session_deleting` event left by a run that is over is resolved by a later `retention apply`: aborted (session kept) if anything depends on it now, else the delete is finished. A reference that cannot be resolved then means keep everything and change nothing: the marker and its fence stay.
- Whether a run is over is never guessed from a process id (round 3). Every apply holds a lease for its whole run and names it in each marker: an exclusive `flock` on `<home>/retention/leases/<run>.lease` (the OS drops it when the process ends, so on the marker's host the test is exact), and a `retention_lease` event per workspace with an expiry the run renews by compare-and-set every 30 s and before every blob delete. Another host may take a lease row over only once it is released or its expiry plus a 60 s grace has passed, by compare-and-set; the run whose row was taken stops before its next delete (`LeaseLost`). A marker of a live lease, the recovering process's own included, is never touched. The recovering run takes each marker over by compare-and-set before it acts, so the markers are under its own live lease while it works. A marker that names no lease was not written by an apply that holds one (it was written by hand, or by a build before leases) and counts as over.
- An upgrade keeps the fences: opening a SQL store builds the fence rows of every fence event already stored, and the Postgres migration does the same in SQL, both idempotent. A session deleted, or mid-delete, before the upgrade stays fenced.
- That backfill runs once per database (CHI-999): the transaction that writes its rows also writes the `store_upgrades` row `fences_backfill` (the Postgres migration `20261217000000_store_upgrades.sql` writes it after the SQL backfill), and an open that finds the row reads no event. The scan, the rows and the mark are one transaction under the database's write lock, so no event lands between the scan and the mark. Every fence event written since writes its own rows. So a build from before the `fences` table must not write to a database a newer build has opened.
- A marker whose `lease` field cannot be read has no proof either way, so recovery never touches it. The way out is named (CHI-995): `rplat retention resolve <marker> --run-is-over`, a person stating that the run is over. The marker is then resolved as an interrupted delete under that command's own lease, and records `declared_over`. Every other marker of its key group still needs its own proof. A marker with a readable lease is never declared over by hand.
- Lease files of runs that are over are removed by the next apply (CHI-999), unless a marker still names the run (there the file is the proof) or the file does not yet name its run (still being created).

## Consequences

- Offline sync (ADR 0003) that brings a record naming a deleted session is refused, not stored: the bytes it names are gone.
- A fence written by hand with only a session id fences only that id; readers still refuse revisions of that session.
- The episode index is not behind the fence. A session indexed with a key during its delete is found by the check after the delete and recorded as an error event (`raw_session_deleted_while_referenced`, `key_holder`).
- A deleted session's keys stay fenced: a new session cannot reuse the same blob key name.

## Considered Options

- A process id and host in the marker (round 2): the current process, a reused pid and a run on another host are all guesses, and the current process counted as abandoned, so an overlapping recovery lifted a live run's fence.
- Per-writer checks after the write (round 1): every writer must remember, and the record stays stored when it finds the event.
- Scanning `links` for fence events on every write: needs the event bodies, so a JSON read per write; a small table is an indexed lookup.
