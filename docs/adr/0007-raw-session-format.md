# Raw sessions: one immutable MCAP file per session

Each session writes exactly one MCAP file with the core `mcap` writer (zstd chunks, no helper packages). It is sealed when the session ends and never rewritten: outcomes, labels and fixes go to the Parquet index or to a derivation, never back into the file. Streams use the schemas from research note 07 so Rerun and Foxglove open the file unchanged: camera frames as `foxglove.CompressedImage` (protobuf, JPEG) and joint state as ROS 2 `sensor_msgs/msg/JointState` (ros2msg, CDR, every joint in a fixed order in every message). Commanded and applied actions are also `JointState`, so they plot next to the state they act on. What no standard schema covers (control source, takeover phase, which policy call and offset produced each action, action chunks as the policy returned them, episode boundaries) goes in three small `rplat_msgs` ros2msg types, which Foxglove parses from the embedded definition and Rerun reads by reflection. Every message carries three times, all uint64 nanoseconds since the Unix epoch on the station clock: the in-message stamp is capture time, `publish_time` is when the station received it, and `log_time` is when the writer wrote it. A session metadata record (`rplat.session`: session, workspace, station and snapshot ids, snapshot digest, format version) makes the index rebuildable from the file alone.

| Topic | Schema | Holds |
| --- | --- | --- |
| `/arm/<role>/joint_states` | `sensor_msgs/msg/JointState` | measured position, velocity, effort |
| `/arm/<role>/action/commanded` | `sensor_msgs/msg/JointState` | the commanded action, in the arm's command form |
| `/arm/<role>/action/applied` | `sensor_msgs/msg/JointState` | the applied action, after System 0 |
| `/camera/<role>/image/compressed` | `foxglove.CompressedImage` | JPEG frame, `frame_id` is the camera optical frame |
| `/control/step` | `rplat_msgs/msg/ControlStep` | control source, takeover phase, policy call id, offset in chunk, flags (late, stale, clamped) |
| `/policy/chunk` | `rplat_msgs/msg/ActionChunk` | each action chunk as the policy returned it, with request and response times |
| `/session/events` | `rplat_msgs/msg/Event` | episode start and end, takeover start and end, stop latch, as a type plus JSON |

- `<role>` is the device role from the station snapshot (`follower`, `cam_top`).
- Action topics assume a joint space command form (position or velocity), which every arm in the plan has. An arm that takes Cartesian commands would add its own schema.
- Strings, not enums, for control source and takeover phase, so no vocabulary is locked into the file format.
- Commanded, applied and control step messages for one control step share the MCAP `sequence` number, which is the step index.
- Capture time per stream: the device time mapped to the epoch if the device gives one, else the host time the sample was read. For commanded actions it is when the control loop issued the step, for applied actions when System 0 passed it through the write boundary, and for an action chunk the capture time of the observation it was conditioned on.

```
# rplat_msgs/msg/ControlStep
std_msgs/Header header
string control_source      # policy, human, scripted_skill, planner, safety_override
string takeover_phase      # autonomous, takeover_start, correcting, handback, pause, sync, blend, rewind
string policy_call_id      # empty when no policy call produced this step
int32 chunk_offset         # -1 when not from a chunk
string[] flags

# rplat_msgs/msg/ActionChunk
std_msgs/Header header     # stamp: capture time of the observation
string policy_call_id
string[] names             # one per column, from the action spec (ADR 0008)
uint32 horizon
float64 dt                 # seconds between steps
float64[] data             # horizon x len(names), row major
builtin_interfaces/Time request_time
builtin_interfaces/Time response_time

# rplat_msgs/msg/Event
std_msgs/Header header
string type
string episode_id          # empty when not tied to an episode
string data_json
```

## Considered Options

- One file per episode (the scaffold's `.npz`): loses what happens between episodes, such as resets and takeovers that cross a boundary. An episode is a label, so it belongs in the index.
- `foxglove.JointStates` for joints: one protobuf stack, but Rerun reads it only by reflection (note 07).
- `CompressedVideo` or raw images: video has keyframe and no-B-frame rules, raw RGB is about 0.9 MB per 640x480 frame. `RawImage` stays allowed for depth (`mono16`, `32FC1`).
- JSON messages: Rerun has no documented JSON path (note 07).
- `log_time` as capture time, as note 07 suggests: leaves no place for write time, which the spec asks for. The MCAP spec defines `log_time` as when the message was recorded, which is the write time, and it stays monotonic in the file. Viewers that sync on capture (Foxglove image sync, Rerun stamp timelines) read the in-message stamp, so they still line up.
