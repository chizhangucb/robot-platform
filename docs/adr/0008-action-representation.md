# Actions: named vectors in chunks, declared by the policy, converted at the station

Every policy declares an action spec and returns action chunks; the station converts each step into the arm's command form before System 0 sees it. The action spec is an ordered list of named components, one per dimension, so any joint count fits. Components are grouped into parts, and each part states its space (`joint_position`, `joint_velocity`, `ee_pose`, `gripper`), its reference (`absolute`, or `delta` from the observed state the chunk was conditioned on), its units, and for `ee_pose` its rotation form (`quat_wxyz`, `rot6d` or `axis_angle`) and frame (a named frame from the station snapshot, such as `follower/base`). An action chunk is a `(horizon, dim)` float matrix plus its step period `dt` and the capture time of its observation. We chose one flat matrix with a name list because it fits all three consumers in research notes 01 and 02: openpi already returns `actions` as `(horizon, dim)`, the GR00T adapter flattens its per-key `(1, T, D)` dict into it in a recorded key order, and LeRobot export writes `action` as a float32 vector whose `names` are the component names. A single-step policy returns horizon 1. How many steps run before the next policy call is an execution setting, not part of the chunk.

- Nothing is lost on conversion: the raw chunk, the commanded action and the applied action are all in the session file (ADR 0007).
- A `delta` part is turned into absolute values at the station, so System 0 always checks absolute values in the arm's own space.
- Stored poses use meters plus `quat_wxyz`, the same order `InitialCondition` uses today. Other rotation forms are converted in the adapter.
- LeRobot export writes the applied action, resampled to the export fps (LeRobot time is `frame_index / fps`, note 01), plus the one bool `intervention` feature from note 01. Takeover phase goes in a side table so stock LeRobot tools still read the export.

A checkpoint stores, as its execution settings: the action spec, the observation spec, horizon, steps executed per policy call, `dt`, the norm stats id, the key map between our component names and the policy's own keys (GR00T modality keys, openpi observation keys), and for a remote policy the server version it was built for (openpi commit or GR00T tag, note 02). A checkpoint missing any of these does not start.

## Considered Options

- One fixed action space, absolute joint position, for every policy: simplest, but the openpi DROID example outputs joint velocities plus gripper position (note 02), and `sim7` has a different action space by design.
- GR00T's dict of named arrays as the common type: keeps names, but every consumer then handles a batch dim and per-key time dims. A flat matrix plus names holds the same information (note 02 recommends this).
- `delta` from the previous action: errors add up along a chunk, and the anchor changes if a step is clamped. Anchoring to the observed state fixes every step's value when the chunk is made.
