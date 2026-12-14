# Raw sessions: one immutable MCAP file per session

Each session writes exactly one MCAP file with the core `mcap` writer. It is sealed when the session ends and never rewritten: outcomes, labels and fixes go to the Parquet index or to a derivation. Streams use the schemas from research note 07 so Rerun and Foxglove open the file unchanged (`foxglove.CompressedImage` for cameras, `sensor_msgs/msg/JointState` for joints and for actions), plus a few `rplat_msgs` ros2msg types for what no standard schema covers. `log_time` is when the data came into being at the station, as note 07 says, because Foxglove plays back and pairs streams in `log_time` order.

## Topics

| Topic | Schema | Holds |
| --- | --- | --- |
| `/arm/<role>/joint_states` | `sensor_msgs/msg/JointState` | measured position, velocity, effort, every joint in a fixed order |
| `/arm/<role>/action/commanded` | `sensor_msgs/msg/JointState` | commanded action, in the arm's command form |
| `/arm/<role>/action/applied` | `sensor_msgs/msg/JointState` | applied action, after System 0 |
| `/arm/<role>/control_step` | `rplat_msgs/msg/ControlStep` | this arm's control source, takeover phase, policy call id, offset in chunk, flags |
| `/camera/<role>/image/compressed` | `foxglove.CompressedImage` | JPEG frame, `frame_id` is the camera optical frame |
| `/policy/chunk` | `rplat_msgs/msg/ActionChunk` | each action chunk as the policy returned it |
| `/policy/predicted_states` | `rplat_msgs/msg/PredictedStates` | states a policy predicts, by policy call |
| `/policy/predicted/<role>/image` | `rplat_msgs/msg/PredictedFrame` | one predicted camera frame, by policy call and offset |
| `/session/events` | `rplat_msgs/msg/Event` | episode start and end, policy load, takeover start and end, stop latch |
| `/session/write_times` | `rplat_msgs/msg/WriteTimes` | write time of every message, one record per writer flush |

- `<role>` is the device role from the station snapshot (`follower_left`, `cam_top`). Each arm has its own topics, so one arm can be under takeover while a policy drives another.
- Inside an arm's topics joint names are bare (`elbow_flex`). In chunks and predicted states, which can span arms, names are `<role>/<joint>`.
- MCAP `sequence`: the step index for commanded, applied and control step messages, so one step's three messages join; the offset for predicted frames; 0 elsewhere.
- Control source and takeover phase are strings, not enums, so no vocabulary is locked into the file format.
- Action topics assume a joint space command form (position or velocity), which every arm in the plan has. An arm that takes Cartesian commands would add its own schema.
- Depth, when needed, uses `foxglove.RawImage` (`mono16`, `32FC1`).

## Times

All times are nanoseconds since the Unix epoch (UTC) on the station clock. Wire types differ: MCAP `log_time` and `publish_time` are uint64 ns, ROS header stamps are `builtin_interfaces/Time` (int32 sec plus uint32 nanosec, so they overflow in 2038 as in ROS 2), protobuf stamps are int64 seconds plus int32 nanos, and `rplat_msgs` arrays use int64 ns.

| Stream | `log_time` and in-message stamp | `publish_time` (receive) |
| --- | --- | --- |
| Joints, cameras | capture: device time mapped to the epoch if the device gives one, else the host time the sample was read | when the station process got the sample |
| Commanded action, control step | when the control loop issued the step | same as `log_time`: the station made it, nothing sat in between |
| Applied action | when System 0 passed it through the write boundary | same as `log_time` |
| Event | when it happened | same as `log_time` |
| Chunk, predicted states and frames | `log_time`: when the response reached the station. Header stamp: capture time of the observation it was conditioned on | same as `log_time` |

- A policy output's header stamp says which observation it answers; offset times `dt` gives the time each row is for. Its `log_time` is the response time so playback never shows a chunk before it existed.
- Write time never touches ordering: the writer adds one `WriteTimes` record per flush, listing topic, `log_time`, `sequence` and write time for every message in it. Topic, `log_time` and `sequence` together identify a message.
- Messages can reach the file a little out of `log_time` order (a camera that lags). MCAP readers sort by `log_time`, so playback is in capture order.

## What the file alone can rebuild

- Metadata record `rplat.session`: session, workspace, station and snapshot ids, snapshot digest, format version, rplat version, planner adapter and version, tool server version.
- `policy_load` event: checkpoint id, norm stats id and inference config, each time a policy is loaded. A session can switch checkpoints (interleaved trials), so this is an event, not metadata. Each chunk also carries its checkpoint id.
- `episode_start` event: episode id, task id and version, trial plan id and trial index, checkpoint id. `episode_end`: episode id and why it ended (finished, aborted, stop latch).
- So the session, episode, stream and event tables can be rebuilt from the file. Outcomes, labels, validity flags, rights and allowed exports are not in raw and live only in the index.

## Message definitions

```
# rplat_msgs/msg/ControlStep          one per arm per control step
std_msgs/Header header
string control_source      # policy, human, scripted_skill, planner, safety_override
string takeover_phase      # autonomous, takeover_start, correcting, handback, pause, sync, blend, rewind
string policy_call_id      # empty when no policy call produced this step
int32 chunk_offset         # -1 when not from a chunk
string[] flags             # late, stale, clamped

# rplat_msgs/msg/ActionChunk
std_msgs/Header header     # stamp: capture time of the observation
string policy_call_id
string checkpoint_id
string[] names             # <role>/<component>, one per column, from the action spec (ADR 0008)
uint32 horizon
float64 dt                 # seconds between rows
float64[] data             # horizon x len(names), row major
builtin_interfaces/Time request_time
builtin_interfaces/Time response_time

# rplat_msgs/msg/PredictedStates      same layout as a chunk
std_msgs/Header header
string policy_call_id
string[] names
uint32 horizon
float64 dt
float64[] data

# rplat_msgs/msg/PredictedFrame
std_msgs/Header header     # stamp: capture time of the observation
string policy_call_id
uint32 offset              # frame is for stamp + offset * dt
float64 dt
string format              # jpeg, png
uint8[] data

# rplat_msgs/msg/Event
std_msgs/Header header
string type
string episode_id          # empty when not tied to an episode
string data_json

# rplat_msgs/msg/WriteTimes
std_msgs/Header header     # stamp: flush time
string[] topics
uint16[] topic_index       # one entry per message written in this flush
int64[] log_time
uint32[] sequence
int64[] write_time
```

## Considered Options

- One file per episode (the scaffold's `.npz`): loses what happens between episodes, such as resets and takeovers that cross a boundary. An episode is a label, so it belongs in the index.
- `log_time` as write time: Foxglove delivers and pairs streams by `log_time`, so writer buffering skews joints against camera frames. A reviewer test with a 40 ms camera delay measured 60 to 79 ms frame age and 20 capture order inversions.
- Write time as a field in every message: impossible for the standard schemas without breaking viewers. One record per flush costs little and keeps ordering intact.
- One control step for the whole station: cannot show one arm under takeover while a policy drives another.
- `foxglove.CompressedImage` for predicted frames: viewers would render it, but it has no field for policy call id and offset.
- `foxglove.JointStates` for joints: Rerun reads it only by reflection (note 07). `CompressedVideo`: keyframe and no-B-frame rules. Raw RGB: about 0.9 MB per 640x480 frame. JSON messages: no documented Rerun path (note 07).
