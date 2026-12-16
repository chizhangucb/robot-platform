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

LeRobot export writes the applied action, so its `action` feature is in each arm's command form, not the policy's form. Its names and spec come from the station snapshot (per arm: joint names, `joint_position` or `joint_velocity`, `absolute`), and that applied action spec is written with the export. Time is not resampled: each exported frame is one recorded control step, and ADR 0019 says what its `frame_index / fps` (LeRobot time, note 01) claims about when it was captured. Takeover is per arm. A one-arm station exports one bool `intervention` feature of shape `(1,)` as note 01 describes. A station with several arms exports `intervention` with shape `(arms,)` and the arm roles as `names`. Takeover phase goes in a side table keyed by episode, frame and arm, so stock LeRobot readers still work. Training a policy whose action spec differs from the applied form (velocity, delta, pose, fewer dimensions) needs a converting derivation first, recorded like any other.

## Stored with a checkpoint

Its execution settings: the action spec, the observation spec, horizon, steps executed per policy call, `dt`, the norm stats id (stated as none for a policy that reads raw values, such as a scripted one), the key map between our component names and the policy's own keys (GR00T modality keys, openpi observation keys), and for a remote policy the server version it was built for (openpi commit or GR00T tag, note 02). A checkpoint missing any of these does not start.

## Considered Options

- One fixed action space, absolute joint position, for every policy: simplest, but the openpi DROID example outputs joint velocities plus gripper position (note 02), and `sim7` has a different action space by design.
- GR00T's dict of named arrays as the common type: keeps names, but every consumer then handles a batch dim and per-key time dims. A flat matrix plus names holds the same information (note 02 recommends this).
- `delta` from the previous action: errors add up along a chunk, and the anchor changes if a step is clamped. Anchoring to the observed state fixes every step's value when the chunk is made.
- Export in the policy's own action form: breaks when conversion changes dimensions, such as a 7 value pose driving 6 joints.
