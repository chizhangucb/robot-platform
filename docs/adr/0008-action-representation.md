# Actions: named vectors in chunks, declared by the policy, converted at the station

Every policy declares an action spec and returns action chunks; the station converts each step into each arm's command form before System 0 sees it. The action spec is an ordered list of named components, one per dimension, so any joint count and any number of arms fit. Components are grouped into parts, and each part states the arm it drives (a role from the station snapshot), its space (`joint_position`, `joint_velocity`, `ee_pose`, `gripper`), its reference (`absolute`, or `delta` from the observed state the chunk was conditioned on), its units, and for `ee_pose` its rotation form (`quat_wxyz`, `rot6d` or `axis_angle`) and frame (a named frame from the snapshot, such as `follower_left/base`). Component names are `<role>/<name>`. An action chunk is a `(horizon, dim)` float matrix plus its step period `dt` and the capture time of its observation. We chose one flat matrix with a name list because it fits all three consumers in research notes 01 and 02: openpi already returns `actions` as `(horizon, dim)`, the GR00T adapter flattens its per-key `(1, T, D)` dict into it in a recorded key order, and LeRobot export writes `action` as a float32 vector with `names`. A single-step policy returns horizon 1. How many steps run before the next policy call is an execution setting, not part of the chunk.

## Conversion at the station

- `joint_position` or `gripper`, `absolute`: used as is.
- `delta`: added to the observed state the chunk was conditioned on, so System 0 always checks absolute values in the arm's own space.
- `joint_velocity` into a position controlled arm: integrated from the previous commanded position over the control period. System 0 checks the resulting position and its speed limit.
- `ee_pose`: needs inverse kinematics, which is out of scope until an arm needs it. Then it belongs to that arm's robot adapter and is declared in its capabilities manifest. A policy with `ee_pose` parts does not start on an arm without it.
- Nothing is lost: the raw chunk, the commanded action and the applied action are all in the session file (ADR 0007).
- Stored poses use meters plus `quat_wxyz`, the same order `InitialCondition` uses today. Other rotation forms are converted in the adapter.

## Export

LeRobot export writes the applied action, so its `action` feature is in each arm's command form, not the policy's form. Its names and spec come from the station snapshot (per arm: joint names, `joint_position` or `joint_velocity`, `absolute`), and that applied action spec is written with the export. Time is resampled to the export fps (LeRobot time is `frame_index / fps`, note 01). One bool `intervention` feature marks takeover frames (note 01); takeover phase goes in a side table so stock LeRobot readers still work. Training a policy whose action spec differs from the applied form (velocity, delta, pose, fewer dimensions) needs a converting derivation first, recorded like any other.

## Stored with a checkpoint

Its execution settings: the action spec, the observation spec, horizon, steps executed per policy call, `dt`, the norm stats id, the key map between our component names and the policy's own keys (GR00T modality keys, openpi observation keys), and for a remote policy the server version it was built for (openpi commit or GR00T tag, note 02). A checkpoint missing any of these does not start.

## Considered Options

- One fixed action space, absolute joint position, for every policy: simplest, but the openpi DROID example outputs joint velocities plus gripper position (note 02), and `sim7` has a different action space by design.
- GR00T's dict of named arrays as the common type: keeps names, but every consumer then handles a batch dim and per-key time dims. A flat matrix plus names holds the same information (note 02 recommends this).
- `delta` from the previous action: errors add up along a chunk, and the anchor changes if a step is clamped. Anchoring to the observed state fixes every step's value when the chunk is made.
- Export in the policy's own action form: breaks when conversion changes dimensions, such as a 7 value pose driving 6 joints.
