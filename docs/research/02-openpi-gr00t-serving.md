# Research 02: openpi and Isaac-GR00T serving protocols

Date: 2026-12-14. Purpose: input for B03 (remote policy client adapters). Primary sources only, read via `gh api` at pinned refs.

Pinned refs:
- openpi `main` @ `215abfb217dbac7d5f1273282331b9b1866c0479` (commit dated 2026-08-24, [commit](https://github.com/Physical-Intelligence/openpi/commit/215abfb217dbac7d5f1273282331b9b1866c0479)). The repo has no tags or releases (empty `tags` API result).
- Isaac-GR00T `main` @ `83485ee431d67abd90f3d7032e917df368bef05f` ([commit](https://github.com/NVIDIA/Isaac-GR00T/commit/83485ee431d67abd90f3d7032e917df368bef05f)), 45 commits ahead of tag `n1.7-release` (GitHub compare API).
- GR00T tags: `n1-release` (published 2025-06-11), `n1.5-release` (2025-12-15), `n1.6-release` (2026-04-15), `n1.6.1-release` (2026-04-23), `n1.7-release` (2026-04-18). Dates from the [releases API](https://api.github.com/repos/NVIDIA/Isaac-GR00T/releases).

## Summary

- openpi: websocket + msgpack with a numpy extension. One request per inference, one response. Server sends a metadata dict first, on connect. Action chunk comes back as `actions`, shape `(action_horizon, action_dim)`. Trivial to reimplement without the SDK (about 60 lines (estimate), needs only `msgpack`, `numpy`, `websockets`).
- GR00T: ZeroMQ REQ/REP + msgpack, endpoint-name dispatch (`get_action`, `get_modality_config`, `reset`, `ping`, `kill`). Action chunk is a dict of named float32 arrays shaped `(B, T, D)`. Wire encoding of ndarrays CHANGED between tags and `main`, so a raw client has to handle both encodings. An HTTP/JSON server existed in N1.5 only (not in the N1.6, N1.7 trees or at `main`).
- Both repos are Apache-2.0 for code. Model weights have separate terms (GR00T: NVIDIA Open Model License; openpi weights: not verified, see Still unknown).
- Both protocols are small enough to speak raw. That fits the rule "nothing outside `rplat.adapters` imports a vendor SDK": the adapter can own a ~100 line (estimate) client and depend only on `msgpack`, `numpy`, `websockets` (openpi) or `pyzmq` (+ `msgpack`) (GR00T).

## Findings

### openpi (Physical Intelligence)

- License: Apache-2.0 per [GitHub repo API](https://api.github.com/repos/Physical-Intelligence/openpi) (`license.spdx_id`). `LICENSE` file not read directly.
- Transport: websocket, default port 8000 ([serve_policy.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/serve_policy.py), `port: int = 8000`). Server bound to `0.0.0.0`. Compression off, `max_size=None` (no frame limit) ([server](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/serving/websocket_policy_server.py)).
- Health check: plain HTTP `GET /healthz` returns `200 OK` on the same port (same server file).
- Metadata handshake: immediately after connect, the server sends one binary frame, a msgpack dict of `policy.metadata` (server file, `await websocket.send(packer.pack(self._metadata))`). Client reads it first (`_wait_for_server` in [websocket_client_policy.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/websocket_client_policy.py)). Contents are policy-specific; the server defaults to `{}`. I did not find a documented schema.
- Request loop: client sends one binary msgpack frame (the observation dict), server replies with one binary msgpack frame (action dict). Reply gets an extra `server_timing` dict (`infer_ms`, `prev_total_ms`) added by the server.
- Errors: on exception the server sends a TEXT frame containing the Python traceback, then closes with code `INTERNAL_ERROR`. Client treats a `str` response as an error (both in the files above).
- Auth: client can send header `Authorization: Api-Key <key>` (client file). The server file I read does not check it, so it is only useful behind a proxy. Do not rely on it.
- msgpack_numpy: custom, not the PyPI `msgpack-numpy`. ndarray becomes `{b"__ndarray__": True, b"data": <bytes>, b"dtype": <dtype.str>, b"shape": <tuple>}`; numpy scalar becomes `{b"__npgeneric__": True, b"data": item, b"dtype": ...}`. Dtypes `V`, `O`, `c` rejected. Keys are BYTES keys ([msgpack_numpy.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/msgpack_numpy.py)).
- Observation keys are per-policy, NOT fixed by the protocol:
  - LIBERO: `observation/image`, `observation/wrist_image` (uint8 HWC, 224x224 in the example), `observation/state` (8 dims), `prompt` (str) ([libero_policy.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/libero_policy.py), `make_libero_example`).
  - DROID: `observation/exterior_image_1_left`, `observation/wrist_image_left` (224x224), `observation/joint_position`, `observation/gripper_position`, `prompt` ([examples/droid/main.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/droid/main.py)).
  - Docs: images should be resized client side and sent as uint8; proprio `state` can be unnormalized, server normalizes ([docs/remote_inference.md](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/docs/remote_inference.md)).
- Action chunk: response key `actions`, shape `(action_horizon, action_dim)` per the doc comment in remote_inference.md. DROID example asserts shape `(10, 8)` (7 joint velocities + gripper position). LIBERO example takes the first `replan_steps` (default 5) of the chunk ([libero main.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py)). The response also contains `state` (from `policy.py`) and `server_timing`.
- Client package: `openpi-client` v0.1.0, in-repo at `packages/openpi-client`; deps `dm-tree`, `msgpack>=1.0.5`, `numpy<2`, `pillow`, `websockets>=11`; Python `>=3.7` ([pyproject.toml](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/pyproject.toml)). It also ships `ActionChunkBroker` (steps one action at a time from a chunk) and `image_tools`.
- Supported models in README include pi0, pi0-FAST, pi0.5 ([README](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md)). The protocol is model-agnostic; keys come from the per-config input transforms.

### Isaac-GR00T (NVIDIA)

- License: code Apache-2.0, model weights under NVIDIA Open Model License ([README License section at main](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/README.md)). N1.7 backbone `nvidia/Cosmos-Reason2-2B` is a gated HF model needing access request (same README). That is a weights-side requirement, irrelevant to the thin client but relevant to whoever hosts the server.
- Transport (N1.6, N1.7, main): ZeroMQ REQ/REP over TCP, default port 5555, server `PolicyServer`, client `PolicyClient` in [gr00t/policy/server_client.py](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/policy/server_client.py). Launch: [gr00t/eval/run_gr00t_server.py](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/eval/run_gr00t_server.py) (`--model-path`, `--embodiment-tag`, `--port`, `--strict`).
- Request envelope (msgpack map): `{"endpoint": <name>, "data": {...}, "api_token": <opt>}`. Endpoint defaults to `get_action` if omitted. Endpoints: `ping`, `kill`, `get_action`, `reset`, `get_modality_config`. Error reply is `{"error": "..."}` (server_client.py).
- No connect-time handshake. The closest equivalent is calling `get_modality_config`, which returns a dict of `ModalityConfig` (video, state, action, language keys plus `delta_indices`). `ModalityConfig` is wrapped as `{"__ModalityConfig__": True, "as_json": ...}` at main (the N1.5 key was `__ModalityConfig_class__`). A raw client can ignore this wrapper and read `as_json` only if it wants the config.
- `get_action` payload at main: `{"observation": {...}, "options": {...}|None}`; reply is a 2-element list `[action_dict, info_dict]` (`PolicyClient._get_action`).
- Observation shape at main ([gr00t_policy.py `check_observation`](https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/policy/gr00t_policy.py)):
  - `video`: dict of camera key to uint8 array `(B, T, H, W, C)`, C must be 3.
  - `state`: dict of state key to float32 array `(B, T, D)`.
  - `language`: dict of key to `list[list[str]]`, shape `(B, T)`, T usually 1.
  - Keys and T come from the embodiment's modality config (`delta_indices` length), so they are per-checkpoint. Fetch them with `get_modality_config`.
- Action chunk at main (`check_action`): dict of action key to float32 `(B, T, D)`, T equals `len(modality_configs["action"].delta_indices)`. So the chunk is per-key, not one concatenated matrix, and has a batch dim.
- Wire encoding of ndarrays (the gotcha):
  - N1.5 (`4af2b622`), N1.6, N1.7 tags: ndarray is `{"__ndarray_class__": True, "as_npy": <np.save bytes>}` (`np.save`, `allow_pickle=False`) ([N1.5 service.py](https://github.com/NVIDIA/Isaac-GR00T/blob/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96/gr00t/eval/service.py), [N1.7 server_client.py](https://github.com/NVIDIA/Isaac-GR00T/blob/n1.7-release/gr00t/policy/server_client.py)).
  - main: encoder switched to PyPI `msgpack_numpy` format (`nd`, `type`, `kind`, `shape`, `data` byte keys), with object dtype refused; the decoder still accepts the old `__ndarray_class__`/`as_npy` form. README says "stronger object-dtype ndarray serialization and cleaner socket timeout behavior" for N1.7 main (README "Detailed changes from N1.6").
  - Consequence: a raw client can SEND `as_npy` (accepted by both old and new servers) but must DECODE both forms from replies.
- Versions and the serving layer:
  - N1.5: `BaseInferenceServer`/`BaseInferenceClient` in `gr00t/eval/service.py`; `get_action` takes the observation dict directly as `data` (no `observation` wrapper); flat keys like `video.<name>` `(T,H,W,C)`, `state.<name>` `(T,D)`, `annotation.<name>` `(T,)` per the [N1.5 policy docstring](https://github.com/NVIDIA/Isaac-GR00T/blob/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96/gr00t/model/policy.py). Also had an optional HTTP server: `POST /act` with `{"observation": ...}` and `GET /health`, using `json_numpy` ([http_server.py](https://github.com/NVIDIA/Isaac-GR00T/blob/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96/gr00t/eval/http_server.py), launched via `scripts/inference_service.py --http-server`).
  - N1.6, N1.7, main: new `gr00t/policy/server_client.py` (nested `video`/`state`/`language` obs, `[action, info]` reply). No HTTP server file in the N1.6 or N1.7 trees (tree listings via the git trees API). Not checked line by line whether N1.6 differs from N1.7 in envelope, only that both have the same file path and the same `as_npy` encoding.
  - N1 (`n1-release`): tag exists; serving code not inspected. See Still unknown.
  - Later than N1.7: none found as a tag. `main` README names N1.7 as latest.
- Auth: optional `api_token` field in the request body, checked by the server (server_client.py). Plain TCP, no TLS. Keep it on a trusted network or tunnel.
- Timeouts: client default `timeout_ms=15000`; a timed out REQ socket must be recreated (the SDK does this). A raw client must do the same, otherwise the REQ state machine wedges.
- SDK footprint: importing `gr00t` pulls torch and the model stack (`server_client.py` imports `gr00t.data.types`). This is a strong reason to write a raw client in rplat rather than depend on it.

### Side by side

| | openpi | Isaac-GR00T (N1.6/N1.7/main) |
|---|---|---|
| Transport | websocket, port 8000, plus `GET /healthz` | ZeroMQ REQ/REP over TCP, port 5555 |
| Serialization | msgpack, custom ndarray ext (`__ndarray__`, bytes keys) | msgpack; ndarray as `as_npy` (tags) or `msgpack_numpy` `nd` form (main) |
| Handshake | server sends metadata dict on connect | none; call `get_modality_config` |
| Request | flat obs dict, no envelope | `{"endpoint":"get_action","data":{"observation":{...},"options":null}}` |
| Obs layout | per-policy flat keys, e.g. `observation/image`, `observation/state`, `prompt` | nested `video{key:(B,T,H,W,3) u8}`, `state{key:(B,T,D) f32}`, `language{key:[[str]]}` |
| Response | dict with `actions` `(H, D)`, `state`, `server_timing` | list `[action_dict, info_dict]`, action values f32 `(B,T,D)` per key |
| Chunk format | one matrix, horizon first | dict of named arrays, batch then time then dim |
| Errors | text frame with traceback, then close | `{"error": str}` reply; client timeout needs socket reset |
| Auth | `Authorization: Api-Key` header sent by client, not checked in server file | `api_token` in body, checked by server |
| Client pkg | `openpi-client` (light: msgpack, numpy, websockets, pillow, dm-tree) | none standalone; `gr00t` import is heavy (torch) |
| License | Apache-2.0 (code) | Apache-2.0 (code); weights NVIDIA Open Model License |

### What a thin rplat client adapter must send and receive

openpi:
- Connect `ws://host:8000`, `compression=None`, `max_size=None`. Read first frame, msgpack-decode it, keep as `server_metadata`.
- Send: msgpack of the obs dict with the exact keys of the served config. Images as uint8 HWC, already resized (224x224 for the shipped configs). State as float array. `prompt` as str.
- Receive: binary frame, decode with the ndarray hook; take `actions` as `(H, D)`. If the frame is text, raise with the traceback. Ignore `server_timing` or log it.
- Re-plan policy (how many of H steps to run) belongs in rplat, not the wire.

GR00T:
- Open ZMQ REQ to `tcp://host:5555`, set send and receive timeouts, recreate the socket after a timeout.
- Startup: send `{"endpoint":"get_modality_config"}`; use it to learn camera keys, state keys, `delta_indices` lengths (T for obs and action).
- Send `{"endpoint":"get_action","data":{"observation":{"video":{...},"state":{...},"language":{...}},"options":null}}` with arrays shaped `(1, T, ...)`, video uint8, state float32.
- Receive: msgpack decode with BOTH ndarray forms; unpack `[action, info]`; action values `(1, T, D)` float32. Surface `{"error": ...}` as an exception.
- rplat should map its own embodiment/slot names to the checkpoint's modality keys (per-checkpoint config, not hard-coded).

## Recommendation

- Write raw-protocol clients inside `rplat.adapters` for both, no vendor SDK import. openpi needs `websockets`, `msgpack`, `numpy`; GR00T needs `pyzmq`, `msgpack`, `numpy`. Avoids torch and the pinned `numpy<2` of `openpi-client`.
- Pin the server version the adapter targets (openpi commit, GR00T tag) in adapter metadata and add a contract test that replays a recorded request/response pair (openpi has `PolicyRecorder` via `--record`, see serve_policy.py) so protocol drift shows up in CI.
- GR00T adapter: support both ndarray encodings on decode from day one; send the `as_npy` form.
- Expose a single rplat chunk type `(horizon, dim)` plus a named-slot map; the adapter flattens GR00T's per-key `(1,T,D)` dict into it and records the key order.
- Do not use the old GR00T HTTP server; it is only in N1.5.

## Still unknown

- openpi `metadata` contents for each shipped config (no schema found; read at runtime and treat as opaque).
- openpi model weight licenses (checkpoints at `gs://openpi-assets`); the README grep found no license statement. Not verified.
- openpi `LICENSE` file text not read; Apache-2.0 comes from the GitHub API field only.
- GR00T N1 (`n1-release`) serving protocol: not inspected.
- GR00T N1.6 vs N1.7 envelope differences: same file path and same `as_npy` encoding confirmed only by grep, not a full diff.
- Whether the N1.6/N1.7/main server accepts a flat (N1.5 style) observation: not tested; assumed no.
- Action chunk length and dims for the specific rplat robots (SO-101): depends on the checkpoint and config, not in the repos' protocol code.
- Live behavior: nothing was run (no server started, no model downloaded); all findings are from source.
- GR00T README Hugging Face link and the NVIDIA Open Model License text were not fetched.

## Links

- https://github.com/Physical-Intelligence/openpi
- https://github.com/Physical-Intelligence/openpi/commit/215abfb217dbac7d5f1273282331b9b1866c0479
- https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/docs/remote_inference.md
- https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/serving/websocket_policy_server.py
- https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/websocket_client_policy.py
- https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/msgpack_numpy.py
- https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/pyproject.toml
- https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/droid/main.py
- https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py
- https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/libero_policy.py
- https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/serve_policy.py
- https://api.github.com/repos/Physical-Intelligence/openpi
- https://github.com/NVIDIA/Isaac-GR00T
- https://github.com/NVIDIA/Isaac-GR00T/commit/83485ee431d67abd90f3d7032e917df368bef05f
- https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/policy/server_client.py
- https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/eval/run_gr00t_server.py
- https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/gr00t/policy/gr00t_policy.py
- https://github.com/NVIDIA/Isaac-GR00T/blob/83485ee431d67abd90f3d7032e917df368bef05f/README.md
- https://github.com/NVIDIA/Isaac-GR00T/blob/n1.7-release/gr00t/policy/server_client.py
- https://github.com/NVIDIA/Isaac-GR00T/blob/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96/gr00t/eval/service.py
- https://github.com/NVIDIA/Isaac-GR00T/blob/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96/gr00t/eval/http_server.py
- https://github.com/NVIDIA/Isaac-GR00T/blob/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96/gr00t/model/policy.py
- https://api.github.com/repos/NVIDIA/Isaac-GR00T/releases
- https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
