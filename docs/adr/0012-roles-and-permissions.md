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
- The person is the unit, not the member record. A login can still end up as several members of one workspace (two adds racing, or two of its addresses added apart). It then holds the roles of all of them. Every change of access acts on the whole person: the members bound to its subject, the members waiting for addresses it claimed there, and, through `member_bound`, every subject that claimed those addresses. This errs toward more: when one login gave up an address and another claimed it, removing either takes both.
- Adding an address that is already a member here (waiting, or claimed) gives the roles to that person. Setting stations sets the person's list (the whole list on the oldest matching role, none on the rest). Removing any of its members removes the person, then looks again and removes anything bound to it in the meantime.
- Claims are versioned writes (`get_versioned`, then `put_expecting`). A claim whose member was removed after it was read is refused, reads again and claims nothing, so a removal always wins. A start token reads the members and their roles once more just before it is written.
- An address added separately that the person never confirmed is a separate entry until they claim it. An Admin sees it in the member list and removes it on its own.
- We considered merging duplicates into one canonical member instead. Moving roles between records races with removal (a merge that lands after a removal moves access onto a member the removal did not see). Binding them all to the subject and acting on the set moves no roles, so there is nothing to undo.
- `member_bound` events act as the address index because the frozen `Member` has no email field. A `Member.email` field (optional, an addition) would make that a plain lookup. It is proposed for the next schema bump, not made here.

## Fresh reads

Requests read membership and logins through short caches (5 s and 30 s). Every change of access, and every start token, reads the login at the login service and the membership at the store, past every cache. A sign-out or a deleted account cannot change access or get a start token.

## Considered Options

- Admins cannot assign themselves stations (a second Admin must): safer against one compromised Admin, but a one-person workspace could never run its own stations.
- Agents may hold Admin: convenient for automation, but it lets an agent choose who may start motion.
- An `AgentKey` or `Membership` record type: not needed. The frozen `Member.login_subject` carries the binding, and the login slot keeps key secrets.
