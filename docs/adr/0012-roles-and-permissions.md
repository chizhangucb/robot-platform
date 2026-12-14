# Roles, permissions and who may change them

A13 adds login and roles. Roles are not a frozen surface (ADR 0010, "Not frozen yet"), so this record is the rule, and `ROLE_PERMISSIONS` in `rplat.api.auth` is the one place it lives in code. It uses the frozen `Workspace`, `Member`, `Role` and `StartToken` records as they are; no schema change.

## The table

| Permission | Operator | Engineer | Admin |
| --- | --- | --- | --- |
| `workspace:read`, `station:read` | yes | yes | yes |
| `session:start` (only on stations in that role's `station_ids`) | yes | no | yes |
| `data:read`, `train:run`, `compare:run`, `sim:run` | no | yes | no |
| `member:read` | no | yes | yes |
| `member:write`, `station:assign`, `agent:write` (changing access) | no | no | yes |

Roles add up: a member holds the union of its roles. Not a member is the same 404 as no such workspace; a member without the permission is 403.

## Who changes access

- Only a person who is an Admin adds or removes members, grants roles, assigns stations and makes agent keys. Non-Admins cannot grant anything.
- An Admin may assign stations and grant roles to themself. A workspace owner must be able to run their own stations, and a second person to approve would block a one-person workspace. Every grant records `Role.granted_by`, the Admin who gave it (a later change of the stations records the Admin who made that change), and leaves an event.
- An agent never holds Admin, and an agent caller never changes access, whatever roles its records say: `ACCESS_WRITES` is taken out of an agent's permissions. Otherwise an agent Admin could add a person of its choosing as Operator on a station, and that person could then give a start, which is the route around ADR 0005 that a review found.
- An agent never holds stations and never gets a start token (ADR 0005).
- The last person who is an Admin of a workspace cannot be removed. Agents do not count.

## Memberships of people

- A person added by email before signing in is a `Member` with `login_subject = email:<address>`. The first login whose provider says it has confirmed that address claims it: `login_subject` becomes that login's subject, and a `member_bound` event records the address and the subject. A reused or changed address inherits nothing after that.
- The person is the unit, not the member record. A login can still end up as several members of one workspace (two adds racing, or two of its addresses added apart). One function (`_person`) says who the person is: the members bound to its subject, the members waiting for addresses it claimed there, and, through `member_bound` events in that workspace, every subject that claimed those addresses. Authorization and every change use it. A login holds the roles of its whole person, and every change of access acts on the whole person.
- Two logins that claimed the same address in a workspace are one person there. They share access, and removing either removes both. A login is in a workspace only where a live member names its subject or its confirmed address; a link through events alone brings no one in.
- Adding an address that is already a member here (waiting, or claimed) gives the roles to that person. Setting stations sets the person's list (the whole list on the oldest matching role, none on the rest). Removing any of its members removes the person.
- An address added separately that the person never confirmed is a separate entry until they claim it. An Admin sees it in the member list and removes it on its own.
- We considered merging duplicates into one canonical member instead. Moving roles between records races with removal (a merge that lands after a removal moves access onto a member the removal did not see). Binding them all to the subject and acting on the set moves no roles, so there is nothing to undo.
- `member_bound` events act as the address index because the frozen `Member` has no email field. A `Member.email` field (optional, an addition) would make that a plain lookup. It is proposed for the next schema bump, not made here.

## Concurrency: one version per workspace

The meta slot writes one record at a time, and a change of access writes several. So changes of membership never write directly. They commit through one version per workspace and a log (`rplat.api.membership_log`).

- **The version.** The workspace's version is the `Workspace` record's row version. The schema has nothing to change on that record after it is made, so only the log moves it on. No schema change was needed.
- **Committing.** Every change of membership commits at that version: a claim, add, grant, set stations, remove (including revoking an agent's key), add agent, and a start token.
  - The change settles the workspace (below), then does all its reads and checks at version `v`, and plans its writes without writing.
  - It commits by creating the log entry for `v`, an `Event` whose id comes from the workspace and `v`. Every meta adapter refuses a put that would change a stored record's `created_at`, so the first commit for `v` is stored and a later one is refused. This is not a true compare-and-set: see "Open: the commit point" below.
  - A change that loses starts again from its reads. A refusal (not found, forbidden, bad input) counts only if it was read at a settled version; otherwise it starts again too.
  - A change may run several times, so it reads its inputs once (an iterator of stations or roles is turned into a tuple first). Planning has no effect outside the plan. Anything outside the log (issuing or revoking an agent key at the login service) happens only after the commit wins, so a change that loses leaves nothing behind.
- **Settling.** Whoever finds a log entry at the current version applies it, then moves the version on with `put_expecting`. That can be any reader or writer, in any process.
  - Applying is idempotent. An update lands only on the row version it was planned against. A create lands only where nothing is stored, with the applier's own `created_at`, so a late applier cannot overwrite it.
  - A change interrupted half way is finished by the next caller.
- **No interleaving.** Two changes in one workspace never interleave: the second to commit planned against what the first left. A removal and a claim, two grants, a grant and a station clear all resolve as if one ran after the other.
- **Reads.**
  - Authorization reads each workspace at a settled version and checks the version is unchanged after the read.
  - A read never fills the cache if a write cleared it while the read ran, or if it read a version older than one this process wrote.
  - Another process's cache can still lag by up to 5 s for ordinary reads; changes and starts never use it.
- **Start tokens.** A start token commits through the log like a change. Afterwards it reads the version and the person again, fresh. If either moved while it was issued, it is refused, and the caller asks again.
- **Proof.** `tests/api/test_access_interleavings.py` runs every ordered pair of nine membership operations with the second landing before each store call of the first (about 2,650 schedules). Each must end as one of the two serial orders.
- **Stalls are safe.** A process that stalls half way through applying an entry cannot undo a later change. An update it lands late is refused by its row version, and a late create is refused by `created_at`.


## Open: the commit point (needs a schema addition)

The commit is a create whose exclusivity rests on `created_at`. Review round 4 showed the gap is reachable on the fake store and on SQLite:
- Two commits for the same version stamped with the same `created_at` both land; the second overwrites the first.
- Both committers read their own nonce back before the overwrite, so both go ahead.
- The overwritten change, a removal in the probe, is never applied.

`tests/api/test_access_review_r4.py::test_same_timestamp_commits_are_exclusive` records this as a strict expected failure.

The fix is a true compare-and-set on the `Workspace` record. `put_expecting` on that record is strict: exactly one caller wins and the rest get `StaleVersion`. But the winner must also record which entry won, and `Workspace` has no field for that. So this needs a schema addition, proposed here and not made:

- **The addition:** `Workspace.membership_entry: Ref("ev") | None = None`. It is optional, defaults to None, and is not a promoted column. It is the id of the log entry committed at the current version and not yet applied. `SCHEMA_VERSION` goes from 3 to 4, with its own ADR (ADR 0010), and `tests/rules/test_contract_freeze.py` is updated. There is no adapter change and no data migration, because existing rows read as None.
- **Commit:** write the plan as an `Event` under a fresh random id, which nothing can collide with. Then call `put_expecting` on the `Workspace` record with `membership_entry` set to that id, against the version that was read with it None. `StaleVersion` means another change won. The loser's plan event is never pointed at, so it is never applied.
- **Settle:** while `membership_entry` is set, apply that entry (idempotent, as now), then `put_expecting` the record back to None. Each change then moves the version twice, once to commit and once to clear.
- **What stays the same:** reads at a settled version, row-version-guarded updates, the cache rules, and the interleaving tests all keep working.
- **Why not without a schema change:**
  - A new head record per workspace still has to be created once, and that create rests on `created_at` again.
  - Writing the plan only after winning leaves a window where the version has moved but nobody can see the plan. That deadlocks a caller nested in that window and strands the workspace if the winner crashes.

## Fresh reads

Requests read membership and logins through short caches (5 s and 30 s). Every change of access, and every start token, reads the login at the login service and the membership at the store, past every cache. A sign-out or a deleted account cannot change access or get a start token.

## Considered Options

- Admins cannot assign themselves stations (a second Admin must): safer against one compromised Admin, but a one-person workspace could never run its own stations.
- Agents may hold Admin: convenient for automation, but it lets an agent choose who may start motion.
- An `AgentKey` or `Membership` record type: not needed. The frozen `Member.login_subject` carries the binding, and the login slot keeps key secrets.
