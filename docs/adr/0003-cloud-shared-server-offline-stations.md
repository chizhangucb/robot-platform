# Shared server in the cloud, stations that work offline

The shared copy of records, the API and the web app run in the cloud by default (Railway, as a standard container, with Postgres on Supabase and files on R2), at a normal web address where every page and call needs a login. We chose this over a private machine so operators at other sites reach it with no extra software. A station never depends on it: the control loop is local, a station keeps running when the network drops, and it syncs when the network returns. The whole platform also still runs on one machine with no network, which is what tests use.

## Consequences (B07 sync)

- A station's retention never deletes a raw session before its record and files are synced to every server the station syncs to (`rplat.store.sync.sync_holds`).
- Synced means the server holds the same bytes now: a sync reads back and hashes what it marked synced, sends again what the server lost, and writes its own bytes again over a damaged copy of its own write.
- A check that does not finish confirms nothing: the sync exits nonzero and retention keeps every session for that server until a check finishes.
- Every file a record names is resolved when it is sent and at verify: a record naming a file neither side holds waits, named.
- A file goes to the server only under a key no other station can hold with other bytes (named for its session, under `stations/<id>/`, or naming its own sha256). Keys are not rewritten, since the server's records name them.

## Considered Options

- Private server on one of our own machines: nothing public, but every operator needs a private-network client.
- Fly.io or Render: equivalent for this workload. Railway won because the account and billing already exist.
