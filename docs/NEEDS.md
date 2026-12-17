# Needs

What the platform cannot prove on its own: each entry needs hardware, a credential, a GPU or money, and names the
exact switch that turns it on. Until then the fakes in `tests/` stand in, and `rplat doctor` lists the adapter as
unavailable with the reason.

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
