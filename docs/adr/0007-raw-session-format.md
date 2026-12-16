# Raw sessions: one immutable MCAP file per session

Each session writes exactly one MCAP file. Once sealed it is never rewritten: outcomes, labels and fixes go to the Parquet index or to a derivation. Streams use the schemas from research note 07 so Rerun and Foxglove open the file unchanged (`foxglove.CompressedImage` for cameras, `sensor_msgs/msg/JointState` for joints and actions), plus a few `rplat_msgs` ros2msg types for what no standard schema covers. `log_time` is when the data came into being at the station, because Foxglove plays back and pairs streams in `log_time` order. The writer marks each episode complete with an explicit `episode_commit` record once every sensor stream has caught up, so a crash loses at most the episode in progress.

## Topics

| Topic | Schema | Holds |
| --- | --- | --- |
| `/arm/<role>/joint_states` | `sensor_msgs/msg/JointState` | measured position, velocity, effort, every joint in a fixed order |
| `/arm/<role>/action/commanded` | `sensor_msgs/msg/JointState` | commanded action, in the arm's command form |
| `/arm/<role>/action/applied` | `sensor_msgs/msg/JointState` | applied action, after System 0 |
| `/arm/<role>/control_step` | `rplat_msgs/msg/ControlStep` | this arm's step index, control source, takeover phase, policy call id, offset in chunk, flags |
| `/camera/<role>/image/compressed` | `foxglove.CompressedImage` | JPEG frame, `frame_id` is the camera optical frame |
| `/policy/chunk` | `rplat_msgs/msg/ActionChunk` | each action chunk as the policy returned it, with the observation messages it consumed |
| `/policy/predicted_states` | `rplat_msgs/msg/PredictedStates` | states a policy predicts, by policy call |
| `/policy/predicted/<role>/image` | `rplat_msgs/msg/PredictedFrame` | one predicted camera frame, by policy call and offset |
| `/session/events` | `rplat_msgs/msg/Event` | the events listed below |
| `/session/commits` | `rplat_msgs/msg/Event` | `episode_commit` and `late_sample_dropped`, written only by the writer |
| `/session/write_times` | `rplat_msgs/msg/WriteTimes` | write time of every message in the chunk it closes |

- `<role>` is the device role from the station snapshot (`follower_left`, `cam_top`). Each arm has its own topics, so one arm can be under takeover while a policy drives another.
- Inside an arm's topics joint names are bare (`elbow_flex`). In chunks and predicted states, which can span arms, names are `<role>/<joint>`.
- MCAP `sequence` is a per-channel counter set by the writer: 0 for the first message on a channel, then +1 per message. Topic plus `sequence` identifies a message.
- One step on one arm: `ControlStep` carries the step index, its stamp equals the commanded action's stamp, and `applied_time` is the applied action's `log_time`.
- Control source and takeover phase are strings, not enums, so no vocabulary is locked into the file format.
- While the stop latch holds, every arm's control step has control source `safety_override` and the flag `stop_latch`.
- Action topics assume a joint space command form (position or velocity), which every arm in the plan has. An arm that takes Cartesian commands would add its own schema.
- Depth, when needed, uses `foxglove.RawImage` (`mono16`, `32FC1`).

## Times

All times are nanoseconds since the Unix epoch (UTC) on the station clock. The station clock is a monotonic clock plus an epoch offset measured at session start. Within a session the offset is only slewed at a bounded rate, never stepped, so an NTP step when an offline station reconnects cannot reorder `log_time`. Each offset measurement is a `clock_sync` event. A station that starts offline with a wrong clock keeps its times in raw; the index applies the correction measured by a later `clock_sync` event, and raw stays untouched.

Wire types differ: MCAP `log_time` and `publish_time` are uint64 ns, ROS header stamps are `builtin_interfaces/Time` (int32 sec plus uint32 nanosec, so they overflow in 2038 as in ROS 2), protobuf stamps are int64 seconds plus int32 nanos, and `rplat_msgs` arrays use int64 ns.

| Stream | `log_time` and in-message stamp | `publish_time` (receive) |
| --- | --- | --- |
| Joints, cameras | capture: device time mapped to the station clock if the device gives one, else the station time the sample was read | when the station process got the sample |
| Commanded action, control step | when the control loop issued the step | same as `log_time`: the station made it, nothing sat in between |
| Applied action | when System 0 passed it through the write boundary | same as `log_time` |
| Event | when it happened | same as `log_time` |
| Chunk, predicted states and frames | `log_time`: when the response reached the station. Header stamp: capture time of the newest observation it consumed | same as `log_time` |

- A chunk lists every message the policy consumed by topic, `log_time` and `sequence`. A `delta` part (ADR 0008) is anchored to the joint states in that list.
- A policy output's offset times `dt` gives the time each row is for. Its `log_time` is the response time, so playback never shows a chunk before it existed.
- Write time never touches ordering. It lives in `WriteTimes` records, one per chunk, listing topic index, `log_time`, `sequence` and write time for every other message in that chunk. `WriteTimes` records do not get write times themselves; their stamp is the time the chunk closed.
- Messages can reach the file a little out of `log_time` order (a camera that lags). MCAP readers sort by `log_time`, so playback is in capture order.

## Commit, crash and recovery

- The writer owns chunk boundaries. It sets the `mcap` chunk size above its own budget so the library never closes a chunk on its own, and closes one (with `Writer.flush()`) when the chunk passes 1 MiB, when 1 s has passed, or at an episode commit.
- Every chunk ends with the `WriteTimes` record for its messages, inside the same chunk. So any chunk that reaches the disk whole carries its own write times.
- `episode_end` alone does not commit: a size or time close can fire before lagging samples from inside the episode arrive. After `episode_end` the writer waits until every sensor stream (joint states and cameras, not station-made streams) has delivered a sample captured after the end, or 0.5 s at most. Then it writes an `episode_commit` record (episode id, start and end `log_time`, the last `sequence` written on every topic, and any sensor streams that had not caught up), closes the chunk with it as the last message before `WriteTimes`, and calls fsync.
- An episode is complete only if its `episode_commit` is in the file. Its messages are those captured between its start and end with a `sequence` at or below the commit's last `sequence` for that topic. Every one of them has exactly one write time.
- A commit also lists `late_streams`: the sensor streams that had not caught up when it was written. That list is information, not a verdict: it flags nothing. The `late_sample_dropped` validity flag is set only when a sample from inside the episode actually arrives after its commit (a `late_sample_dropped` record), as the vocabulary says. A stream that never delivers (a dead camera) is the integrity gate's to find (stream rate, missing fields). A commit forced by closing the session carries `"session_end": true` in its data. Sensor streams are assumed to arrive in capture order, so a reordered sample from inside a committed episode is handled as a late one. These are notes on format version 1, which no file has been written in yet.
- A sample captured inside an episode that arrives after its commit (lag beyond 0.5 s) is still written, but dropped from that episode: the writer adds a `late_sample_dropped` record (episode id, topic, `sequence`), and the index gives the episode the `late_sample_dropped` validity flag.
- The station does not start the next episode until the previous one is committed, so at most one episode is ever incomplete.
- The session metadata record is written outside chunks right after the file header, so it survives any crash.
- A crash leaves an unsealed file: no footer or summary, and the stock `make_reader().iter_messages()` raises on it. Recovery stream-reads every whole chunk into a new sealed file, as a recorded derivation (operation `recover_unsealed`, the hash of the original bytes); a message on a channel with no channel record is left out, never a crash, and the rest of its chunk is kept, each message under its own channel id's channel and schema (two channels may share a topic). What was left out is named in the derivation (`skipped_chunks`) and its log time spans are written into the copy (metadata `rplat.recovery.gaps`), so every episode whose span overlaps one is indexed `incomplete` as well as `recovered`, through the recovery or from the copy alone; the derivation names those episodes (`incomplete_episodes`) and any left with no control step). The original is kept untouched and flagged unsealed in the index, so "never rewritten" still holds. An episode with no `episode_commit` in the recovered file is marked incomplete.

## What the file alone can rebuild

- Metadata record `rplat.session`: session, workspace, station and snapshot ids, snapshot digest, session mode (teleop, autonomous, dagger, watch, trial, sim), operator (member id), format version, rplat version, planner adapter and version, tool server version.
- `policy_load` event: checkpoint id, norm stats id, inference config, and the action spec with its sha256, so raw chunk columns can be read from the file. The spec is stored as a string of canonical JSON (sorted keys, no spaces, UTF-8) and the sha256 is taken over exactly those bytes. One each time a policy is loaded. A session can switch checkpoints (interleaved trials), so this is an event, not metadata. Each chunk also carries its checkpoint id.
- `episode_start` event: episode id, task id and version, trial plan id and trial index, checkpoint id or planner config id (whichever ran it, ADR 0011), source (`real`, `sim`, `generated`), and the initial condition, including the sim seed.
- `teleop_load` event (teleop sessions, A07): the teleop adapter name, the action spec with its sha256, and the inference config of the driver, written in place of `policy_load`. A teleop episode has no `checkpoint_id` (a person is not a checkpoint), its control steps have control source `human`, and its chunks (the device's target as read) carry an empty checkpoint id.
- On a simulated station the `episode_start` initial condition's `objects` are where the scene really was right after the reset (read from the simulator), not what the run asked for. The `scene_reset` event keeps the request as asked. Coverage maps count the recorded placements.
- `episode_end` event: episode id and why it ended (finished, aborted, stop latch). When the station judges a finished episode's outcome as it ends (a simulated station in `rplat collect`, A07), the event also carries `outcome_evidence`: the verdict and the facts it was read from, in one read of the simulator (ball and tray positions, ball speed, time settled, in tray), so an outcome label can be checked from the raw file alone. The label itself still lives in the index.
- `recording_complete` event (A07): the last event a run writes before it seals the file, and only when no write failed or was interrupted. It is the file's positive word that the recording is whole. The writer owns it (`SessionWriter.mark_whole`): it keeps the recording's problem in memory (any exception inside a write, a chunk close or a commit, Ctrl-C included, and any failure the station's guard saw), refuses the marker when there is one, commits every episode first, then closes to data and writes the marker. Every write after it is refused and listed, and the run reports the list; the file stays whole. A recording with a problem is never sealed: the writer closes the chunk in progress (unless a file step such as a chunk close, a sync or the footer failed part way, after which the library is never asked to write again), closes the file with no footer and says why (`left_unsealed`), so `recover_unsealed` keeps every sample that reached the disk. Each write call, and each control step from System 0's command to its three records, holds a stop signal (Ctrl-C, SIGTERM, SIGHUP, SIGQUIT) until it is done: every System 0's stop latch is set at once, and only the interrupt waits, so it lands between writes, never inside one. The handler is in place for a whole episode, from before System 0 arms until after it disarms, and latches before anything else runs. The latch never waits for the control thread: while the handler is in place the control thread and the threads rplat starts block the stop signals, and a stop thread takes them (through Python's wakeup fd) and sets the latch, within a millisecond measured while the control thread sat in a 100 ms disk write, a C lock wait or pure Python. The one limit is a C call that holds Python's interpreter lock throughout: nothing written in Python runs until it returns. A full garbage collection is such a call, so each episode freezes the heap it starts with (`gc.freeze`, which moves lists and walks nothing) and a collection during it walks only what the episode made; the heap is thawed and collected at the episode's end, once the handler is put back and System 0 has disarmed (a 12.8 ms collection measured inside an armed episode of a 20 episode `rplat collect`; with 3 million objects frozen a collection took under 0.1 ms and a stop during it latched in 0.3 ms). In `rplat collect` SIGTERM and SIGHUP (when at their default action; an ignored SIGHUP under nohup stays ignored) stop the run as Ctrl-C does: the file is sealed and indexed, and the exit status is 128 plus the signal number. Applied means recorded: System 0 counts every arm write it starts, and a run writes this event only when the file holds one applied action per write; a gap is a `record_failed` with part `applied_unrecorded`. The station's guard counts a write as done only when the writer returned it; anything that escapes before that marks the recording failed. A commit is done only once its record is written and its chunk closed and synced; a failed commit stays pending, and nothing commits a recording with a problem. A run indexes a sealed file only if it has this event, no `record_failed`, a commit for every `episode_start`, and the writer saw no problem; a catch-up asks the same of the file alone. A file that fails is skipped with a line naming it and why, never indexed on the strength of a failure event that may not have been written. An index rebuild (`Index.rebuild`) still reads every file. `rplat index rebuild` (CHI-988) runs it under the index lock, so it is safe next to a running collect: it leaves out, with a line, an unsealed or unreadable file that no index lists (a run still writing has one, and nothing on disk tells it from a crash), and recovers such files only with `--recover-unsealed`; it checks every file the index lists against its row by identity (the session id inside it and its sha256) before it reads, recovers, sweeps or switches anything, since a file name says where a session was, not what is there now; it refuses to unlist a session whose raw file is not in the folder or now holds another session unless `--unlist-missing` is given, and to recover or index again a listed file whose bytes changed, or that is unsealed and was never recovered, unless `--recover-unsealed` is given (a listed file that cannot be read always refuses); and a rebuild that would switch in exactly the rows the index holds switches nothing.
- How a run ends (S3, CHI-1004, CHI-990, CHI-980). A run's file is removed, never sealed or indexed, when the run stopped (Ctrl-C or a failure) before System 0 gave any event of motion (`motion_started`, `motion_stopped`, `torque_off`), made no arm write and is not armed: nothing moved and the file holds no episode. A latched System 0 refuses a start at its gate before any write, so a refused start keeps no file either. A start that fails past its gate (it may have turned torque on; System 0 holds) is a motion attempt and keeps its file. Any other file is kept. Reading the sealed file back runs with stop signals held; cut short twice by an interrupt that is no signal, the run claims nothing about the file and the next catch-up checks it. A run's interrupt is reported as an interrupt, never as a failed step. Before a sealed, whole file is indexed (by its run or by a catch-up) its exact bytes are put in the blob store under its index key `sessions/<file>` (a key that holds other bytes is never overwritten); a put that fails is named and never stops the indexing. A catch-up rebuilds each finished episode's outcome from the `outcome_evidence` its run recorded and the `teleop:<device>` label from `teleop_load`, under the index lock, never over a decided outcome; tags given on the command line are not in the file and are not rebuilt. A run cut short after its index committed reports the file as indexed (read from the index) and names its blob key once the put is done; a later catch-up restores the labels of an indexed session whose finished episodes lack them (the outcome, or for teleop the `teleop:<device>` label), reading the file only for such a session: it is opened once, hashed as it is copied through that handle, and only the copy is parsed, when its sha256 is the index's `raw_sha256` and the file is unchanged since it was opened (otherwise nothing is restored and the catch-up names it). `rplat run` records its outcome (`task_success()`, read at the episode's end) as `outcome_evidence` too, so a cut run gets its outcomes back the same way; a `task_success()` of None is unknown, with no evidence. A run whose file another catch-up indexed first adds only the labels missing, under one index lock. `rplat station enroll` enrols under the index lock, as a first run does.
- `takeover_start` and `takeover_end` events: `{"arm": "<role>"}`. `stop_latch` and `stop_latch_cleared`: station wide. `clock_sync`: the measured offset.
- What a stop guarantees, exactly. System 0 checks the latch at a final gate right before each arm write, with nothing after it but the write. No write begins its final gate after the latch is set; at most one write already past its gate (a stop that lands between the gate and `robot.act`) still completes, about 30 us after the latch. No check in software can close that gap, and System 0 never makes the latch wait for a write to close it. Every `stop_latch` a System 0 records says which, whoever set the latch (a stop signal, System 0's own hold, a button): `write_in_flight` is `null` when no arm write of that System 0 had passed its final gate and not yet returned when the latch was set, else `{"arm_write": n, "step": k}`, System 0's count of that write and the control step it was for. The write decides, not a snapshot read by whoever set the latch: the final gate reads the latch's trip count and marks the write open in one step under a small lock of that System 0 (never held across I/O, never taken by the setter), and the write, as it returns or raises, reads the count again under the same lock and lists itself if the latch was set meanwhile, before it stops being open. Each stop event carries the trip number of its set, and each System 0's own listener names its write from that record, so an inactive System 0 never masks the armed one's, with several armed each file names its own, and a write that ended before the event was built is still named. A write its gate refused was never in flight and is not named. A System 0 that cannot decide records `{"undetermined": why}`, and a run that could not record a System 0 event as it was writes a `record_failed` with part `stop_event` instead of `recording_complete`. Nothing on the stop path iterates a collection another thread can change: the stop hooks and System 0's registry are dicts read with one `copy()`.

- What a stop path guarantees an episode off the main thread (A07). Only the main thread can put the stop handler in place, so such an episode arms only while a main thread scope has, with the stop thread taking the signals. The handler gets a new number each time a scope puts it in place, and a System 0 that arms while it is in place keeps that number. A scope never ends under a System 0 armed under it: its end marks the handler not in place, sets the latch of every System 0 armed under that number (as a stop signal would: a flag, no I/O, no lock; the stop event, `by: "stop_scope"`, is recorded after), and only then puts the handlers back. A System 0 arming as the scope ends checks right after it arms that its number is still in place and latches itself if not, so one of the two always sees the other. An episode whose System 0 armed with no handler in place (the scope ended between the episode's check and the start) holds before its first write. A System 0 armed with no handler in place (outside any scope) relied on none and is not latched by a later scope's end. A stop that came in under a handler's number ends arming under that number (round 9): a stop signal latches only the System 0s that exist as its hooks are walked, so the latch path first stores the number as stopped (one store, no lock, no I/O); a System 0 arming under a stopped number latches itself as it arms (the same check as a scope's end), and an episode off the main thread refuses before it arms (`NoStopPath`). A new scope gets a new number and arms again.
- Meta store calls hold a stop signal the same way (A12, `stop_signals.whole` on the SQL meta adapters, the usage ledger and the spent token table): while the handler is in place on the main thread each call runs to its end and the interrupt lands after it, so a Ctrl-C never leaves a transaction half done or a SQLite write lock held by a connection nobody closes. A promotion row and the station pointer it moves are held as one block (A11 `_commit`). Outside any scope a store call runs as is.
- Stop signals in an armed scope, System 0 driven outside the loop, and the frozen heap (S1, CHI-1069, CHI-1010). Inside an armed scope (an episode's `watching`, or `stop_signals.armed`) SIGTERM and SIGHUP at their default action end the run as Ctrl-C does, latched first, whatever the command: the file is sealed, never left by a killed process; a held block on its own keeps their default action. One whose handler ran inside a finalizer (a `__del__`, a weakref callback, rplat's own hooks among them) is dropped by Python there, so the scope raises it again at its end, whether the command put SIGTERM on `as_interrupt` or left it at its default action. Code that drives System 0 itself (the System 0 proof, the sim generator's rollouts, replays and recorded starts) arms it through `stop_signals.armed`, the control loop's contract: the stop handler in place from before it arms until after it disarms, off the main thread only while a main thread scope has the stop path in place (else `NoStopPath` before anything arms), a hold on any exception, and one episode at a time, never armed across a generator's `yield`. Episodes that overlap (one starts on a thread before another ends) would keep the heap frozen and growing for good, so once 8 have started (been let through or frozen it) since its last thaw, counted in one step with the check so episodes starting together cannot all pass, the next waits, before it arms (inside its scope, counted and given back there, so an interrupt never leaves it counted), until the running ones end and the heap is thawed and collected (at most 30 s, and never for a System 0 armed outside an episode; a `heap_frozen` event then says why it stayed frozen).
- A hold latches first (CHI-1130). `System0.hold()`, from any thread (a monitor, the rescue desk, the watchdog, an abnormal exit), sets the latch before anything else, lock free and with no I/O, the way a stop signal does. It then tells the listeners (the `stop_latch` event), and only then takes System 0's command lock to end the start; the start is ended even if a listener raised (an interrupt while the event is written). Before, it took the lock first, and a caller commanding back to back re-took it within microseconds, so the stop waited up to a quarter of the watchdog time while thousands of writes went out. A hold inside System 0 (a failure under the lock it holds) keeps the same order: latch, listeners, then the end of the start, which a raising listener no longer skips. Every stop path now sets the latch before it waits on anything: a stop signal and a scope's end (a flag only, listeners after the interrupted write), a hold (flag, listeners, then the lock), and System 0's own checks (under the lock they already hold). The final gate guarantee above is unchanged: no write begins its final gate after the latch is set. If the lock stays busy (a write stuck in bus I/O, or a caller that keeps commanding after its refusal), `hold()` waits for it at most a quarter of the watchdog time, then returns with the latch set and the watchdog stopped, and the lock holder ends the start as it next checks the latch.
- Event ids are not stored in raw. On rebuild they are derived the same way every time: `ev_` plus the first 80 bits of sha256 over session id, topic and `sequence`, in the ADR 0009 alphabet.
- So the session, episode, stream and event tables can be rebuilt from the file. Outcomes, labels, validity flags, provenance, rights and allowed exports are not in raw. They live only in the index, because people decide or correct them after capture and the raw file cannot change. The raw file records only facts known at capture: source, station, operator, snapshot.

## Message definitions

```
# rplat_msgs/msg/ControlStep          one per arm per control step
std_msgs/Header header     # stamp: when the step was issued, equals the commanded action's stamp
uint64 step
string control_source      # policy, human, scripted_skill, planner, safety_override
string takeover_phase      # autonomous, takeover_start, correcting, handback, pause, sync, blend, rewind
string policy_call_id      # empty when no policy call produced this step
int32 chunk_offset         # -1 when not from a chunk
string[] flags             # late, stale, clamped, stop_latch
builtin_interfaces/Time applied_time   # log_time of this step's applied action, 0 if none

# rplat_msgs/msg/ActionChunk
std_msgs/Header header     # stamp: capture time of the newest observation consumed
string policy_call_id
string checkpoint_id
string[] names             # <role>/<component>, one per column, from the action spec (ADR 0008)
uint32 horizon
float64 dt                 # seconds between rows
float64[] data             # horizon x len(names), row major
builtin_interfaces/Time request_time
builtin_interfaces/Time response_time
string[] obs_topics        # every message the policy consumed
int64[] obs_log_time
uint32[] obs_sequence

# rplat_msgs/msg/PredictedStates      same layout as a chunk, without the observation list
std_msgs/Header header
string policy_call_id
string[] names
uint32 horizon
float64 dt
float64[] data

# rplat_msgs/msg/PredictedFrame
std_msgs/Header header     # stamp: capture time of the newest observation consumed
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

# rplat_msgs/msg/WriteTimes           last message of every chunk
std_msgs/Header header     # stamp: when the chunk closed
string[] topics
uint16[] topic_index       # one entry per other message in this chunk
int64[] log_time
uint32[] sequence
int64[] write_time
```

## Considered Options

- One file per episode (the scaffold's `.npz`): loses what happens between episodes, such as resets and takeovers that cross a boundary. An episode is a label, so it belongs in the index.
- `log_time` as write time: Foxglove delivers and pairs streams by `log_time`, so writer buffering skews joints against camera frames. A reviewer check with a 40 ms camera delay measured 60 to 79 ms frame age and 20 capture order inversions.
- Write time as a field in every message: impossible for the standard schemas without breaking viewers. One record per chunk costs little and keeps ordering intact.
- Letting the `mcap` library close chunks by size: a chunk can then close between messages and their `WriteTimes` record, and a crash leaves messages with no write time. A review check found 32 of 619 recovered messages like that.
- `episode_end` in a closed chunk as the commit: a 1 s or 1 MiB close can seal it before a lagging camera frame from inside the episode is written. A review check with 100 ms lag showed it, and the sweep in PR 7 finds it at 100 and 400 ms lag.
- Repairing the crashed file in place: breaks "never rewritten" and loses the evidence of what the crash left.
- `sequence` as the step index: two events at the same `log_time` would share a key. A writer counter per channel cannot collide, and the step index moved into `ControlStep`.
- Wall clock time with NTP steps: a step back on reconnect reorders `log_time` inside one session.
- One control step for the whole station: cannot show one arm under takeover while a policy drives another.
- `foxglove.CompressedImage` for predicted frames: viewers would render it, but it has no field for policy call id and offset.
- `foxglove.JointStates` for joints: Rerun reads it only by reflection (note 07). `CompressedVideo`: keyframe and no-B-frame rules. Raw RGB: about 0.9 MB per 640x480 frame. JSON messages: no documented Rerun path (note 07).
