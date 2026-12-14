# Workspace.membership_entry: a compare-and-set commit for membership changes

Schema version 4. Slots and System 0 are unchanged.

## Context

ADR 0012 sends every change of membership in a workspace (claim, add, grant, set stations, remove, add agent, start token) through one version per workspace and a log. The commit point was the create of a log entry at an id derived from the workspace and the version. Its exclusivity rested on adapters refusing a put that changes a stored `created_at`.

Review round 4 showed that is not exclusive:
- Two commits stamped with the same `created_at` both land, on the fake store and on SQLite.
- The second overwrites the first.
- Both committers read their own nonce back, so both go ahead, and the overwritten change (a removal) is never applied.

The only strict compare-and-set the meta slot has is `put_expecting` on an existing record. Exactly one caller wins; the rest get `StaleVersion`. The `Workspace` record is the one that always exists for the workspace, and its row version is already the membership version. But a commit has to record which entry won, and `Workspace` had no field to hold that.

## Decision

- **The field.** `Workspace` gains `membership_entry: Ref("ev") | None = None`. It is the id of the log entry committed at the record's current row version and not applied yet. None means every committed change is applied.
- **Committing.**
  - Write the plan as an `Event` (type `membership_change`) under a fresh random id. Nothing else can collide with it.
  - Then call `put_expecting` on the `Workspace` record, setting `membership_entry` to that id, against the version `v` it was read at with the field None.
  - Exactly one change wins `v`. A loser gets `StaleVersion`, starts again from its reads, and marks its own entry `lost`. An entry nothing points at is never applied.
- **Settling.**
  - While `membership_entry` is set, whoever reads the workspace applies that entry (idempotent, as in ADR 0012) and marks it `applied`.
  - It then calls `put_expecting` to set the field back to None.
  - Each change moves the version twice: `v` to `v + 1` on commit, and `v + 1` to `v + 2` when cleared. A settled version always has the field None.
- **New members and roles.**
  - The committer writes them just before it commits, under fresh ids only it uses, in a form that grants nothing: a member with no login subject, and a role held by such a member.
  - Applying turns them on with an update guarded by row version, like every other update.
  - So no applier ever creates a record that a later change may have changed since. A change that loses leaves its inert records behind; they are never live.
  - Only start tokens and events are created when an entry is applied. Nothing changes them afterwards, so a late duplicate writes the same content.
- **Crash.** A winner that sets the pointer and dies before applying leaves the workspace at `v + 1`, pointing at its entry. The next reader or writer, in any process, applies it and clears it.
- **Every read that can meet a pointer settles it first.**
  - Workspace discovery only finds live members, and a new member is inert until applied. So, before it looks, a login's discovery settles every workspace whose pending entry turns on a member for that login's subject or confirmed address. A member added by a change that died is reached on their own first request.
  - It then reads members after settling. An inert record counts only if the settled state turned it on. One left by a lost entry is never pointed at, so it stays inert and its login gets NotFound.
  - A read inside a workspace (`_read_person`, `list_members`, a change's answer) is taken at a settled version: settle, read, check nothing committed meanwhile.
  - `ensure_home` does not settle, and need not: it only creates home records that do not exist yet, never changes one, and decides no access.
- **Additive only.**
  - The field is optional and defaults to None. It is not a promoted column and has no index.
  - There is no adapter change and no data migration: a version 3 row, which has no such key in its stored body, reads as None.
  - Nothing outside `rplat.api.membership_log` sets it, and the API does not return it.
- **Out of scope.** `Member.email`, proposed in ADR 0012, is not part of this bump. It stays proposed.

## Consequences

- Nothing in the commit or in applying rests on `created_at` any more.
- `tests/api/test_access_review_r4.py::test_same_timestamp_commits_are_exclusive` now passes on both stores. A new test races two committers that both read `v` before either sets the pointer, and another kills a winner between setting the pointer and applying.
- A change costs one more write than before (the clear).

## Considered Options

- **A per-workspace head record of its own kind.** It still has to be created once, and that create would rest on `created_at` again.
- **Writing the plan only after winning.** After the version moves there is a window where nobody can see the plan. A caller nested in that window deadlocks, and a winner that crashes strands the workspace.
- **An insert-only primitive in the meta slot.** That is a slot interface change (slots version 3) touching every adapter, for something one optional field does.
