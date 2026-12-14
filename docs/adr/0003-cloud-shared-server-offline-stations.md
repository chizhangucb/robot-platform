# Shared server in the cloud, stations that work offline

The shared copy of records, the API and the web app run in the cloud by default (Railway, as a standard container, with Postgres on Supabase and files on R2), at a normal web address where every page and call needs a login. We chose this over a private machine so operators at other sites reach it with no extra software. A station never depends on it: the control loop is local, a station keeps running when the network drops, and it syncs when the network returns. The whole platform also still runs on one machine with no network, which is what tests use.

## Considered Options

- Private server on one of our own machines: nothing public, but every operator needs a private-network client.
- Fly.io or Render: equivalent for this workload. Railway won because the account and billing already exist.
