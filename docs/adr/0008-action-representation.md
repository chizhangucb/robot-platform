# Actions: named vectors in chunks, declared by the policy, converted at the station

Every policy declares an action spec and returns action chunks: a `(horizon, dim)` float matrix whose columns are the spec's named components. The station converts each step into each arm's command form before System 0 sees it, and exports use that applied form. We chose one flat matrix with a name list because it fits all three consumers in research notes 01 and 02: openpi already returns `actions` as `(horizon, dim)`, the GR00T adapter flattens its per-key `(1, T, D)` dict into it in a recorded key order, and LeRobot export writes `action` as a float32 vector with `names`.

## Action spec and chunks

- The action spec is an ordered list of named components, one per dimension, so any joint count and any number of arms fit. Component names are `<role>/<name>`.
- Components are grouped into parts. Each part states the arm it drives (a role from the station snapshot), its space (`joint_position`, `joint_velocity`, `ee_pose`, `gripper`), its reference (`absolute`, or `delta` from the observed state the chunk was conditioned on), its units, and for `ee_pose` its rotation form (`quat_wxyz`, `rot6d` or `axis_angle`) and frame (a named frame from the snapshot, such as `follower_left/base`).
- The spec and its sha256 are written into the session file at every policy load (ADR 0007), so raw chunk columns can be read from the file alone.
- A chunk carries its step period `dt` and lists the observation messages it consumed (ADR 0007). A single-step policy returns horizon 1. How many steps run before the next policy call is an execution setting, not part of the chunk.

## Conversion at the station

- `joint_position` or `gripper`, `absolute`: used as is.
- `delta`: added to the joint state the chunk lists as consumed, so System 0 always checks absolute values in the arm's own space.
- `joint_velocity` into a position controlled arm: integrated from the previous applied position over the control period, so a clamped step does not wind up. System 0 checks the resulting position and its speed limit.
- `ee_pose`: needs inverse kinematics, which is out of scope until an arm needs it. Then it belongs to that arm's robot adapter and is declared in its capabilities manifest. A policy with `ee_pose` parts does not start on an arm without it.
- Nothing is lost: the raw chunk, the commanded action and the applied action are all in the session file (ADR 0007).
- Stored poses use meters plus `quat_wxyz`, the same order `InitialCondition` uses today. Other rotation forms are converted in the adapter.

## Export

LeRobot export writes the applied action, so its `action` feature is in each arm's command form, not the policy's form. Its names and spec come from the station snapshot (per arm: joint names, `joint_position` or `joint_velocity`, `absolute`), and that applied action spec is written with the export. Time is resampled to the export fps (LeRobot time is `frame_index / fps`, note 01). Takeover is per arm. A one-arm station exports one bool `intervention` feature of shape `(1,)` as note 01 describes. A station with several arms exports `intervention` with shape `(arms,)` and the arm roles as `names`. Takeover phase goes in a side table keyed by episode, frame and arm, so stock LeRobot readers still work. Training a policy whose action spec differs from the applied form (velocity, delta, pose, fewer dimensions) needs a converting derivation first, recorded like any other.

## Stored with a checkpoint

Its execution settings: the action spec, the observation spec, horizon, steps executed per policy call, `dt`, the norm stats id (stated as none for a policy that reads raw values, such as a scripted one), the key map between our component names and the policy's own keys (GR00T modality keys, openpi observation keys), and for a remote policy the server version it was built for (openpi commit or GR00T tag, note 02). A checkpoint missing any of these does not start.

## Considered Options

- One fixed action space, absolute joint position, for every policy: simplest, but the openpi DROID example outputs joint velocities plus gripper position (note 02), and `sim7` has a different action space by design.
- GR00T's dict of named arrays as the common type: keeps names, but every consumer then handles a batch dim and per-key time dims. A flat matrix plus names holds the same information (note 02 recommends this).
- `delta` from the previous action: errors add up along a chunk, and the anchor changes if a step is clamped. Anchoring to the observed state fixes every step's value when the chunk is made.
- Export in the policy's own action form: breaks when conversion changes dimensions, such as a 7 value pose driving 6 joints.

## Amendment (E1, 2026-12-16): imported data, and rates near the export rate

Robotics Lead decision on CHI-1006 (2026-12-15): exports of imported data are allowed, labelled, never silent. CHI-1025 asked for a stated tolerance on `--fps`.

- **Commanded as a stated stand-in.** A LeRobot dataset records the action that was sent, never what a safety layer passed on, so an imported session has no applied action. An episode none of whose steps has an applied action, in a session whose own `source_import` event names the `lerobot_import` importer, exports its commanded action. The export says so wherever its action is described: `action_source: commanded` in `rplat_export.json` (top level and per episode) and in each format's own metadata (LeRobot `meta/info.json` and its episodes table, GR00T `meta/info.json` and `meta/episodes.jsonl`, RLDS `rlds_features.json`), and the action spec names the commanded action as its source.
- **Captured data still needs the applied action.** Data captured here, copies of it (rollout, watch), any other importer, an import event that names no importer, and an imported episode with some applied steps and some without are all refused by name, as before.
- **One export, one action source.** A revision that mixes episodes with the applied action and LeRobot imports is refused by name: one `action` column never holds both.
- **Rates near the export rate.** The export rate chosen without `--fps` stays exact (CHI-1014). A rate given with `--fps` also takes an episode whose stated rate is within 0.2 percent of it (`RATE_TOLERANCE`: the NTSC rates, such as 29.97 Hz at 30), and the export records each episode's stated rate (`recorded_hz`) and every stated rate (`recorded_rates_hz`). Frames are still not resampled (the "resampled" sentence under Export above is stale; CHI-1022 owns it) and the drift check still judges every frame's time against the export rate, so a 29.97 Hz piece longer than about 1000 frames is refused at `--fps 30` with the way out. A refusal of a near rate without `--fps` names the `--fps` that takes it.
- **An import reads what an export states.** `rplat import lerobot` keeps an rplat export's `action_source` and `recorded_rates_hz` in the session's `source_import` provenance, refuses one it cannot read, and refuses an `action` or `observation.state` feature that states an `fps` other than `info.json`'s. A dataset's sessions state `info.json`'s `fps` exactly and keep its `timestamp`, with one exception (round 1, coordinator decision, replacing "its sessions state `info.json`'s `fps` exactly" for this case): when an rplat export states each episode's `recorded_hz` and carries its real capture times (`capture_time_ns` in a GR00T export, `time_ns` in a LeRobot export's `meta/rplat_frames.parquet`, where `timestamp` is only `frame_index / fps`), each session keeps the capture times and states its episode's recorded rate. So a 29.97 Hz recording exported with `--fps 30` comes back as 29.97 Hz with its own times, and its next export without `--fps` is refused and names `--fps 30`, exactly like the first. Timing is never invented: recorded rates other than `fps` with no per-episode `recorded_hz` or no capture times, places that disagree on a rate, and one `--group dataset` session over several rates are all refused by name. A plain third-party dataset, which states none of this, is imported as before.
- **A task for imported episodes.** Imported episodes carry no task, so any recipe picks them, but a recipe needs a task id. `rplat import lerobot` records one task per workspace and dataset revision (its name and instruction are the dataset's own task text when it states exactly one) and prints its id. A recipe with no task, or a task that is not a task id, says so and names this.
