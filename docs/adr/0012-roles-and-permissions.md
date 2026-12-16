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
| `rights:decide` (an episode's licence and which exports it allows, ADR 0016) | no | no | yes |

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
  - It writes its plan as an `Event` under a fresh random id, then commits with `put_expecting` on the `Workspace` record, setting `membership_entry` to that entry (ADR 0013). Exactly one change wins `v`.
  - A change that loses starts again from its reads. A refusal (not found, forbidden, bad input) counts only if it was read at a settled version; otherwise it starts again too.
  - A change may run several times, so it reads its inputs once (an iterator of stations or roles is turned into a tuple first). Planning has no effect outside the plan. Anything outside the log (issuing or revoking an agent key at the login service) happens only after the commit wins, so a change that loses leaves nothing behind.
  - A removed agent never holds a working key, in any order:
    - A removal can commit, apply and revoke between `add_agent`'s commit and its key existing. So `add_agent` issues the key, then reads the member again at a settled version. If it was removed meanwhile, `add_agent` revokes the key itself and refuses. If it is still live, any later removal revokes after the key exists.
    - An agent key is good only while its member is live. `Access.identify` refuses an agent key whose member is not live at a settled version of its workspace, with the cached answer cleared on every change this `Access` makes. So a key the login service still accepts (a removal that died before revoking) reaches nothing.
    - A member's id is its activation: once removed, nothing makes that member live again (a new agent is a new member), so the subject alone decides.
  - Start tokens are the other thing made after a commit. The token is created when its entry is applied, and the change's answer then re-authorizes fresh and checks that nothing committed on top before it hands the token out, so no removal falls between. Spending a token after a later removal is System 0's to check and is out of scope here.
- **Settling.** Whoever finds `membership_entry` set applies that entry, then clears the field with `put_expecting`. That can be any reader or writer, in any process.
  - Applying is idempotent. An update lands only on the row version it was planned against. New members and roles are written inert before the commit and turned on by such an update (ADR 0013).
  - A change interrupted half way is finished by the next caller.
- **No interleaving.** Two changes in one workspace never interleave: the second to commit planned against what the first left. A removal and a claim, two grants, a grant and a station clear all resolve as if one ran after the other.
- **Reads.**
  - Authorization reads each workspace at a settled version and checks the version is unchanged after the read.
  - A read never fills the cache if a write cleared it while the read ran, or if it read a version older than one this process wrote.
  - Another process's cache can still lag by up to 5 s for ordinary reads; changes and starts never use it.
- **Start tokens.** A start token commits through the log like a change. Afterwards it reads the version and the person again, fresh. If either moved while it was issued, it is refused, and the caller asks again.
- **Proof.** `tests/api/test_access_interleavings.py` runs every ordered pair of nine membership operations with the second landing before each store call of the first (about 2,650 schedules). Each must end as one of the two serial orders.
- **Stalls are safe.** A process that stalls half way through applying an entry cannot undo a later change: an update it lands late is refused by its row version.


## The commit point (ADR 0013)

Up to review round 4 the commit was a create whose exclusivity rested on `created_at`, and round 4 showed that two commits stamped with the same `created_at` could both land. ADR 0013 replaces it with a true compare-and-set: `Workspace.membership_entry` (schema version 4), set with `put_expecting`. The commit, settling and crash recovery are described there.

## Fresh reads

Requests read membership and logins through short caches (5 s and 30 s). Every change of access, and every start token, reads the login at the login service and the membership at the store, past every cache. A sign-out or a deleted account cannot change access or get a start token.

## Cache staleness

- **The bound.** Another process that cached an answer may keep it after a change for at most `cache_s` from when its read began. That covers a removed person, a removed agent, and roles or stations taken away. A hit never extends an entry. `cache_s` defaults to 5 s and must be 0 to 30 s (`MAX_CACHE_S`); 0 turns the caches off.
- **The process that makes a change** clears its own caches, so it sees the change at once. A fresh check, or a process with nothing cached, also sees it at once.
- **Agent keys.** An agent key is good only while its member is live. The login slot's own cache (30 s on Supabase) therefore cannot stretch the window: a key `Access` has not checked within `cache_s` is checked against the member again.
- **Why it is accepted.** A request costs no store read, and what the window can still reach is reading, and the non-motion runs (data, training, comparison, simulation). Those are the same things the caller could do a moment before the change.
- **Always fresh and settled, never the cache:**
  - every check of a permission in `ALWAYS_FRESH`: `member:write`, `station:assign` and `agent:write` (changing who may do what), and `session:start` (what can move an arm). `authorize` forces this itself, so a route's `requires(...)` dependency is fresh for these too and no caller can opt out;
  - every membership, role, station and agent change: `add_member`, `grant_role`, `assign_stations`, `remove_member` and `add_agent` check the caller with `_admin`;
  - issuing an agent key: `add_agent` checks the new member is still live after the key exists;
  - issuing a start token: `issue_start_token` checks before and after.

## R3: the rights permission (CHI-987)

Up to R3 only a member holding the Admin role by name could decide a licence (`RIGHTS_ROLES` in `rplat.data.index`), and the check read members and roles through `Access`'s private helpers. Now:

- **`rights:decide` is a permission like any other.** `ROLE_PERMISSIONS` gives it to Admin, and only Admin, so who may decide is unchanged. Deciding a licence (`Index.add_label(..., "license", ...)`, `rplat data license`) and granting or withdrawing an export (`Index.decide_export`, `rplat data allow-export`) check the permission, not the role name: a role table that gives it to another role lets that role decide, with no other code change. The refusal names the member, the roles it holds and the roles that grant the permission.
- **A person's only.** An agent member is refused whatever its roles grant (ADR 0016), as before.
- **Always fresh.** `rights:decide` is in `ALWAYS_FRESH`: a route that checks it with `authorize` reads the login and the membership past every cache, as for changes of access and starts. No route checks it today.
- **The public member check.** `Access.member_access(workspace_id, member_id)` returns the `Principal` a login of that member would get (its whole person's roles, an agent never holding `ACCESS_WRITES`), read past every cache at one settled version of the workspace's membership. `Access.check_member(workspace_id, member_id, permission)` adds the permission check, with `authorize`'s words. `WorkspaceNotFound` (a `NotFound`) when the workspace has no record, `NotFound` when the member is not live there. It is for checks of a named member who is not the caller (a licence decision records who made it); a caller's own request still goes through `authorize`. The rights check uses it and no private helper.
- **Open (Chi):** whether any role other than Admin should hold `rights:decide` (for example a data steward, or Engineer). Unchanged here; giving it to a role changes what that role means and needs this table amended.

## Considered Options

- Admins cannot assign themselves stations (a second Admin must): safer against one compromised Admin, but a one-person workspace could never run its own stations.
- Agents may hold Admin: convenient for automation, but it lets an agent choose who may start motion.
- An `AgentKey` or `Membership` record type: not needed. The frozen `Member.login_subject` carries the binding, and the login slot keeps key secrets.
