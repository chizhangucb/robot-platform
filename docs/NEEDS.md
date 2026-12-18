# Needs

What the platform cannot prove on its own: each entry needs hardware, a credential, a GPU or money, and names the
exact switch that turns it on. Until then the fakes in `tests/` stand in, and `rplat doctor` lists the adapter as
unavailable with the reason (`missing env X`, `missing package X`, `needs hardware X` or `needs running service X`).
Without any of them, `uv run pytest` and `uv run rplat demo` run whole, offline, on one machine (`docs/status.md`).

## Every switch

| Needs | Kind | Switch | Without it |
| --- | --- | --- | --- |
| SO-101 follower arm on a bench, a person there | hardware | station robot `so101` (`usb_serial`), `uv pip install pyserial`, a start token per motion; `docs/runbooks/bench-readonly.md`, `bench-motion.md` | `robot:so101` "needs hardware so101_follower"; the fake Feetech bus (`tests/adapters/fake_feetech/`) runs |
| SO-101 leader arm | hardware | teleop `so101_leader` (`--teleop so101_leader`) | "needs hardware so101_leader"; `sim_leader` runs |
| USB camera | hardware | sensors `uvc` in the station config, OpenCV (`cv2`) | "needs hardware uvc_camera"; the sim cameras run |
| Gamepad | hardware | teleop `gamepad` (`--teleop gamepad`), `pygame` | "needs hardware gamepad" |
| A real PLC on the line | hardware | `rplat line run --line modbus` or `--line opcua` with `--line-config plc.yaml` (`uv sync --extra modbus` or `--extra opcua`) | "needs hardware modbus_plc" / "opcua_plc"; the fake PLC and the local Modbus and OPC UA test servers run |
| NVIDIA RTX GPU running Isaac Lab (rented: money) | hardware, money | `RPLAT_ISAAC_SERVER=tcp://127.0.0.1:PORT` (an ssh tunnel to the box running `python -m rplat.adapters.simulator.isaac_server`), station `sim6-isaac`; 5 USD cap per the plan | "needs hardware nvidia_rtx_gpu"; the fake Isaac server runs |
| A GPU box for training jobs | hardware, money | `<home>/compute.yaml` target `ssh` and `RPLAT_SSH_HOST`; the ledger cap gates the spend | `compute:ssh` "missing env RPLAT_SSH_HOST"; the fake cloud runs |
| openpi or GR00T model server | GPU, weights | station config `policy: {adapter: openpi or gr00t, url: ...}` (below) | "needs running service"; the fake vendor servers run |
| LeRobot policies, trainer and dataset reader | package (large) | `uv sync --extra lerobot` | "missing package lerobot"; the `lerobot` tests skip naming the extra; the v2 export loads in `tests/e2e/lerobot_v3_reader.py` |
| Planner model (Anthropic) | credential, money | `RPLAT_PLANNER=frontier` and `ANTHROPIC_API_KEY` | `planner:frontier` "missing env ANTHROPIC_API_KEY"; the `rule` and `fake_llm` planners run |
| Planner model (local VLM) | GPU | `RPLAT_PLANNER=local_vlm` and `RPLAT_LOCAL_VLM_URL` (`RPLAT_LOCAL_VLM_MODEL`, `RPLAT_LOCAL_VLM_KEY`) | "missing env RPLAT_LOCAL_VLM_URL" |
| VLM judge (OpenRouter) | credential, money | `OPENROUTER_API_KEY` and a judge naming the model (below) | `judge:vlm` "missing env OPENROUTER_API_KEY"; `fake_vlm` runs |
| Remote blob store (R2, S3, B2) | credential, money past the free tier | `RPLAT_BLOB=s3`, `RPLAT_S3_BUCKET`, `RPLAT_S3_ENDPOINT`, `RPLAT_S3_ACCESS_KEY_ID`, `RPLAT_S3_SECRET_ACCESS_KEY` (or `*_FILE`), `RPLAT_S3_PROVIDER` (`r2`, `b2`); cap `RPLAT_QUOTA_BYTES` or `quota.cap_bytes` (`docs/runbooks/storage.md`) | "missing env RPLAT_S3_BUCKET"; the local folder store, and moto in tests |
| Postgres (Supabase) for records | credential | `RPLAT_META=postgres`, `RPLAT_PG_URL` (`RPLAT_PG_PASSWORD` or `_FILE`), `uv sync --extra postgres` | "missing env RPLAT_PG_URL"; SQLite. CI's `postgres` job runs the Postgres tests on a throwaway container |
| ClickHouse for metrics | a server | `RPLAT_METRICS=clickhouse`, `RPLAT_CLICKHOUSE_URL`, `uv sync --extra clickhouse` | "missing env RPLAT_CLICKHOUSE_URL"; its live tests skip |
| Sign-in (Supabase) | credential | `RPLAT_LOGIN=supabase`, `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY` | the fake login in tests (`RPLAT_ALLOW_FAKE_LOGIN=1`); a plain local home has its local owner |
| Google sign-in | Chi's approval of the OAuth client | not declared until she approves it (`rplat.adapters.login.supabase`) | email sign-in |
| Hosted app (Railway) | account, money (hard limit set by Chi) | every push to `main` deploys (`docs/runbooks/deploy.md`) | `rplat serve` and `rplat web` run locally |
| A Hugging Face dataset import | network | `rplat import lerobot <hub repo>` | local LeRobot folders import offline |

## The deployed app shows the same build (C13)

`GET /health` answers with no login and says which commit the container runs: `{"status": "ok", "build": "<sha>"}`
(`RPLAT_BUILD` if a deploy sets it, else Railway's `RAILWAY_GIT_COMMIT_SHA`; `unknown` when neither is a commit id).
Checking it needs no account: after a merge, `curl -s https://<deployed host>/health` and compare `build` with
`git rev-parse origin/main` (`docs/runbooks/sim-proof.md`). Making or changing the deploy itself needs Chi's Railway
account and is never done by an agent.

## Live proofs behind a switch

Off in CI and by default; each runs a real path on this Mac (some need the extra or service named):

| Proof | Switch |
| --- | --- |
| A10 first trained policy | `RPLAT_A10_LIVE=1 uv run pytest tests/improve/test_live_proof.py` |
| A11 recipes and promotion | `RPLAT_A11_LIVE=1 uv run pytest tests/improve/test_live_proof_a11.py` |
| A12 demo inside 10 min | `RPLAT_A12_LIVE=1 uv run pytest tests/e2e/test_v0.py` |
| A13 sign-in on Supabase | `RPLAT_A13_LIVE=1` and `SUPABASE_*`, `--force-enable-socket`: `tests/api/test_login_live.py` |
| B02 LeRobot policy and trainer | `RPLAT_B02_LIVE=1` and `--extra lerobot`: `tests/adapters/test_b02_live_proof.py` |
| B15 v1 stage test inside 15 min | `RPLAT_B15_LIVE=1 uv run pytest tests/e2e/test_v1.py -k budget -s` |
| C02 rollouts on ten stations | `RPLAT_C02_LIVE=1 uv run pytest tests/fleet/test_live_proof_c02.py` |
| C05 export loaded by LeRobot | `--extra lerobot`: `tests/data/test_export_live.py` |
| C11 on-prem compose, network off | `RPLAT_DEPLOY_LIVE=1` and a Docker daemon: `tests/deploy/test_onprem_live.py` |
| C12 ClickHouse | `RPLAT_CLICKHOUSE_URL` and `--force-enable-socket`: `tests/adapters/test_c12_clickhouse_metrics.py` |

## Real openpi and GR00T policy servers (B03)

The `openpi` and `gr00t` policy clients (`src/rplat/adapters/policy/openpi.py`, `gr00t.py`) are proven only
against the fakes in `tests/adapters/fake_servers/`, which speak each vendor's wire format. No real model server has
been started and no weights have been downloaded.

**Needs:** a GPU host, the checkpoint (openpi: `gs://openpi-assets`, weight terms not yet verified; GR00T: N1.6 or
later, weights under the NVIDIA Open Model License, N1.7's backbone is a gated Hugging Face model), and the wrapper
below so the server speaks rplat profile 1. Both servers' code is Apache-2.0
(`docs/research/02-openpi-gr00t-serving.md`).

**Switch:** a station config naming the server.

```yaml
policy:
  adapter: openpi            # or gr00t
  url: ws://gpu-host:8000    # gr00t: tcp://gpu-host:5555
  keys: {follower/joint_states: observation/state, cam_top: observation/image, instruction: prompt}
  # gr00t: keys like {follower/joint_states: state.single_arm, cam_top: video.front, instruction: language.task}
  # gr00t: action_keys: [[single_arm, 5], [gripper, 1]]
  server_version: openpi@215abfb   # optional pin; the checkpoint's execution settings may pin it too
  timeout_s: 1.0
```

Then `rplat doctor` lists the adapter as needing a running service until one answers, and `rplat run` connects,
checks the handshake, probes 200 round trips against half the control period and records where the policy ran in
the session's `policy_selected` event.

### rplat profile 1

Neither wire has a call id or a model identity, so the client refuses a server as shipped, by name. The profile is
a thin wrapper around the vendor's own server, no fork:

- **Identity.** The server states the model it serves: `artifact:<sha256>` of the checkpoint, or
  `settings:<sha256>` for a policy defined by its settings (the same text `rplat.adapters.policy.http.served_identity`
  gives). The station pins it to the checkpoint it runs. It may also state a `server_version`.
- **Call id.** Each request carries `rplat/call_id`; each reply echoes it and states `rplat/identity`. A reply for
  another call, or from another identity, stops the run.
- **openpi** (`scripts/serve_policy.py` @ 215abfb): put `rplat/identity` (and `rplat/server_version`) in the
  `metadata` passed to `WebsocketPolicyServer`, and wrap the policy so `infer(obs)` pops `rplat/call_id` from `obs`
  and adds it and `rplat/identity` to the result. Keep no policy state across connections: reset is a new
  connection.
- **GR00T** (`gr00t/policy/server_client.py`, N1.6 or later): `server.register_endpoint("rplat_info", lambda: {...},
  requires_input=False)` returning `identity` and `server_version`, and wrap `get_action` so it reads
  `options["rplat/call_id"]` and puts it and `rplat/identity` in the returned `info`.

Not supported: openpi's `Api-Key` header and GR00T's `api_token` (no secrets in station configs), TLS (`wss://`), and
GR00T's `kill` endpoint (never sent).

### Proof to run when the host exists

One run per server: start the wrapped server, run
`uv run rplat run --station sim6 --policy scripted --config <station.yaml>` for one episode (any policy whose
identity the server states), and paste the `policy_selected` facts (identity, p50 and p99 of the probe) and the
episode result into the PR that turns it on.

## VLM judge (C09)

The `vlm` judge (`src/rplat/adapters/judge/vlm.py`) asks a hosted vision-language model through OpenRouter's chat
completions endpoint. It is proven only through `fake_vlm`, which runs the same prompt and reply parsing over an
in-memory stand-in. No request has been sent to a real model.

**Needs:** an OpenRouter key with a spend limit (Chi), and Chi's pick of model (the default, `google/gemini-2.5-flash`,
is a placeholder). Until then `rplat doctor` lists `judge:vlm` as unavailable with `missing env OPENROUTER_API_KEY`
and its conformance test skips with that reason.

**Switch:** `OPENROUTER_API_KEY` in the environment, and a judge record naming the model:
`Judge(kind="model", adapter="vlm", config={"model": "<model id>"})`.

**Also needed for a useful run:** judge evidence read from recorded sessions carries no camera frames yet, so
`rplat judge validate vlm` on recorded sessions reports every episode unknown (not validated). Reading the last
camera frame of each episode into the evidence is a follow-up.

### Proof to run when the key exists

`rplat judge validate <vlm judge id> --against human --session <a session with camera streams and person labels>`.
Pass: agreement reported with its interval. Its cost is one model call per episode.
