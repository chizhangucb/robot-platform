# Ids: type prefix plus 16 random base32 characters

Every record id is a type prefix, an underscore, and 16 characters drawn at random from lowercase Crockford base32 (`0123456789abcdefghjkmnpqrstvwxyz`, no i, l, o or u), for example `ep_3f9k2m7q8x1d4c6v`. Random, so stations make ids offline with no server (ADR 0003). Sixteen characters is 80 bits: a billion ids of one type collide with odds of about 4 in 10 million (birthday bound, n squared over 2 to the 81). Lowercase base32 is safe in URLs, file names and blob keys, and easy to read aloud. Ids are global and say nothing about the workspace: the workspace is a field on every record, and every access check reads that field, never the id, so a leaked id grants nothing and ids stay short. Ids are opaque: nothing parses the body. Ids rebuilt from a raw file (event ids, ADR 0007) are derived instead of random: the first 80 bits of a sha256 over their source, in the same alphabet, so a rebuild gives the same ids. Prefixes are 2 to 4 lowercase letters from one table in `rplat.schema`, one per type, never reused.

Today `rplat.schema.new_id(prefix)` returns `prefix + "_" + secrets.token_hex(6)`: 12 hex characters (48 bits), any prefix string, no check. F06 replaces it. There is no stored data to migrate.

Starting prefixes (F06 owns the full table): `ws` workspace, `mem` member, `site` site, `sta` station, `snap` station snapshot, `tpl` template, `task` task, `ses` session, `ep` episode, `ds` dataset revision, `ck` checkpoint, `ns` norm stats, `job` training job, `pc` policy call, `tp` trial plan, `tr` trial, `cmp` comparison, `pro` promotion, `rnd` round, `ro` rollout, `exp` experiment, `ev` event.

## Considered Options

- Keep 12 hex characters: 48 bits is too few for ids made offline across a fleet. Ten million ids of one type have a 16.3% chance of a collision.
- UUIDv4: 36 characters, noisy in URLs and logs.
- ULID or UUIDv7: sortable by time, which helps Postgres index locality, but leaks creation time and is longer. Records already carry `created_at`.
- Ids scoped to a workspace, or sequence numbers: need a central counter, which an offline station does not have, and would need rewriting if records ever move between workspaces.
