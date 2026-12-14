# 07: MCAP schemas for camera images and joint state

Researched 2026-12-14. Primary sources only. Findings are from docs and source. The write path was run and opened in Rerun 0.46.1, see Live check.

## Summary

- Images: use `foxglove.CompressedImage` (protobuf, `format: jpeg`). Both Foxglove and Rerun read it with no conversion.
- Joint state: use ROS 2 `sensor_msgs/msg/JointState` (`ros2msg` schema, `cdr` messages). Foxglove 2.48+ drives a URDF from it, and Rerun turns it into Scalars. `foxglove.JointStates` also exists and Foxglove reads it, but Rerun's supported-types page does not list it (reflection only).
- Timestamps: always set `log_time` (and `publish_time` = `log_time` unless the sensor gives a real one), and also fill the in-message timestamp. Viewers differ on which they use.
- Python: `mcap` core writer plus separate pip packages `mcap-protobuf-support` and `mcap-ros2-support` (not extras).

## Findings

### Foxglove schema list (JointState exists)
- Foxglove lists 50 message types including `CompressedImage`, `RawImage`, `CompressedVideo`, `JointState`, `JointStates` ([schema index](https://docs.foxglove.dev/docs/visualization/message-schemas/introduction)). Confirmed against the `.proto` files in the SDK repo ([foxglove-sdk protos](https://github.com/foxglove/foxglove-sdk/tree/main/schemas/proto/foxglove)).
- `foxglove.CompressedImage`: `timestamp`, `frame_id`, `data` (bytes), `format`. Supported `format` values: `jpeg`, `png`, `webp`, `avif` ([proto](https://github.com/foxglove/foxglove-sdk/blob/main/schemas/proto/foxglove/CompressedImage.proto)).
- `foxglove.RawImage`: `timestamp`, `frame_id`, `width`, `height`, `encoding`, `step`, `data`. Encodings include `rgb8`, `bgr8`, `mono8`, `mono16`, `32FC1`, `nv12`, bayer variants ([proto](https://github.com/foxglove/foxglove-sdk/blob/main/schemas/proto/foxglove/RawImage.proto)).
- `foxglove.CompressedVideo`: one frame per message, formats `h264`, `h265`, `vp9`, `av1`. No B frames. h264/h265 must be Annex B, keyframes carry SPS ([proto](https://github.com/foxglove/foxglove-sdk/blob/main/schemas/proto/foxglove/CompressedVideo.proto)). Overkill for us.
- `foxglove.JointStates`: `timestamp` plus `repeated JointState joints`. `JointState`: `name`, optional `position`, `velocity`, `acceleration`, `effort` (radians or meters) ([JointStates](https://docs.foxglove.dev/docs/visualization/message-schemas/joint-states), [JointState](https://docs.foxglove.dev/docs/visualization/message-schemas/joint-state)).
- Schema names per encoding for JointStates: protobuf and JSON use `foxglove.JointStates`, ROS 2 uses `foxglove_msgs/msg/JointStates`. The docs say "You must use the schema names specified above for Foxglove to recognize the schema." ([JointStates](https://docs.foxglove.dev/docs/visualization/message-schemas/joint-states)).

### ROS 2 types
- ROS 2 `sensor_msgs/msg/JointState` fields: `std_msgs/Header header`, `string[] name`, `float64[] position`, `float64[] velocity`, `float64[] effort`. `Header` is `builtin_interfaces/Time stamp` + `string frame_id` ([JointState.msg](https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/JointState.msg), [Header.msg](https://github.com/ros2/common_interfaces/blob/rolling/std_msgs/msg/Header.msg)).
- Foxglove Image panel accepts ROS 2 `sensor_msgs/msg/Image` and `sensor_msgs/msg/CompressedImage` as well as the foxglove types ([Image panel](https://docs.foxglove.dev/docs/visualization/panels/image)).

### MCAP encoding names
- `message_encoding` registry values: `ros1`, `cdr`, `protobuf`, `flatbuffer`, `capnproto`, `cbor`, `msgpack`, `json` ([registry](https://mcap.dev/spec/registry)).
- `schema_encoding` values: empty string, `protobuf`, `flatbuffer`, `capnproto`, `ros1msg`, `ros2msg`, `ros2idl`, `omgidl`, `jsonschema` ([registry](https://mcap.dev/spec/registry)).
- protobuf: schema `name` is the fully qualified message name (e.g. `foxglove.CompressedImage`), `data` is a binary FileDescriptorSet made with `protoc --include_imports --descriptor_set_out` ([registry](https://mcap.dev/spec/registry)).
- ros2msg: `name` like `sensor_msgs/msg/JointState`, `data` is the concatenated `.msg` text, each dependency preceded by a line of 80 `=` and `MSG: <name>` ([registry](https://mcap.dev/spec/registry)). The ros2 profile uses `cdr` messages and channel metadata `offered_qos_profiles` ([registry](https://mcap.dev/spec/registry)).
- Plain JSON: `message_encoding=json` with `jsonschema` schema encoding, or an empty schema encoding for self-describing data ([registry](https://mcap.dev/spec/registry)). Foxglove still needs the exact foxglove schema names to recognize a JSON schema ([JointStates](https://docs.foxglove.dev/docs/visualization/message-schemas/joint-states)). Rerun docs do not mention JSON or jsonschema anywhere I read, so JSON is not a documented path there ([decoders](https://rerun.com/docs/reference/mcap/decoders-explained), [message formats](https://rerun.com/docs/reference/mcap/message-formats)).

### What Foxglove panels need
- Image panel: raw, compressed or video schemas above. Compressed encodings: `webp`, `jpeg`, `jpg`, `png`, `avif` ([Image panel](https://docs.foxglove.dev/docs/visualization/panels/image)).
- Image panel sync uses `header.stamp` (ROS) or the `timestamp` field (Foxglove), not log time. Only applies when "Sync timestamps" is on ([Image panel](https://docs.foxglove.dev/docs/visualization/panels/image)).
- 3D panel URDF layer: control mode "Joint states" with a topic. Each message must list every joint in the URDF, no partial merging ([3D panel](https://docs.foxglove.dev/docs/visualization/panels/3d)).
- Foxglove 2.48.0 (March 17, 2026) added URDF driven directly by `sensor_msgs/JointState`, with `foxglove.JointStates` also supported ([changelog](https://docs.foxglove.dev/changelog/foxglove/v2.48.0)). Older apps need TF.
- Plot panel: numeric fields by FoxQL path, X-axis timestamp source is log time, header stamp, custom field, or publish time (optional MCAP field). Schemaless JSON arrays need an explicit `[:]` ([Plot panel](https://docs.foxglove.dev/docs/visualization/panels/plot)).

### What Rerun's MCAP loader supports
- MCAP import first appeared in Rerun 0.25 as experimental, covering ROS 2 `sensor_msgs`, `std_msgs`, `geometry_msgs`, `builtin_interfaces`. Two timelines per message: `log_time` and `publish_time` ([blog](https://rerun.com/blog/introducing-experimental-support-for-mcap-file-format)). The blog post has no exact date.
- Current docs are for 0.46.1. Message decoders: `ros2msg`, `ros2_reflection`, `protobuf`, with `raw` as fallback; a `foxglove` lens set converts Foxglove protobuf to archetypes ([decoders](https://rerun.com/docs/reference/mcap/decoders-explained)).
- Mappings: `sensor_msgs/JointState` to Scalars; `sensor_msgs/Image` and `foxglove.RawImage` to Image; `sensor_msgs/CompressedImage` and `foxglove.CompressedImage` to EncodedImage; `foxglove.CompressedVideo` to VideoStream. No Foxglove JointState is listed, so it falls to protobuf reflection (queryable components, no archetype) ([message formats](https://rerun.com/docs/reference/mcap/message-formats)).
- Timelines: ROS header stamps go to `ros2_timestamp`; schemas with a `.timestamp` field go to a `timestamp` timeline ([message formats](https://rerun.com/docs/reference/mcap/message-formats)).
- CLI: `rerun file.mcap` opens directly; `rerun mcap convert in.mcap -d ros2msg -o out.rrd` converts ([CLI reference](https://rerun.com/docs/reference/mcap/cli-reference)). ROS 1 is not supported semantically.

### How the Python `mcap` package writes these
- Core `mcap.writer.Writer(output, chunk_size=1 MiB, compression=ZSTD, ...)`. Methods: `register_schema(name, encoding, data) -> schema_id`, `register_channel(topic, message_encoding, schema_id, metadata) -> channel_id`, `add_message(channel_id, log_time, data, publish_time, sequence=0)`. Times are nanoseconds ([writer.py](https://github.com/foxglove/mcap/blob/main/python/mcap/mcap/writer.py)).
- `mcap_protobuf.writer.Writer.write_message(topic, message, log_time, publish_time)` registers the schema (as protobuf) and channel for you; `publish_time` defaults to `log_time` ([writer.py](https://github.com/foxglove/mcap/blob/main/python/mcap-protobuf-support/mcap_protobuf/writer.py)). It needs a generated `_pb2` class, which you produce by compiling the proto yourself.
- `mcap_ros2.writer.Writer`: `register_msgdef(datatype, msgdef_text)` then `write_message(topic, schema, message, log_time, publish_time)`; channels use `cdr`, profile `ros2` ([writer.py](https://github.com/foxglove/mcap/blob/main/python/mcap-ros2-support/mcap_ros2/writer.py)).
- Install: separate packages `pip install mcap-protobuf-support` and `pip install mcap-ros2-support` ([protobuf README](https://github.com/foxglove/mcap/blob/main/python/mcap-protobuf-support/README.md), [ros2 README](https://github.com/foxglove/mcap/blob/main/python/mcap-ros2-support/README.md)). Not extras of `mcap`.

### Timestamps in the spec
- `log_time`: "Time at which the message was recorded." `publish_time`: "Time at which the message was published. If not available, must be set to the log time." Both uint64 nanoseconds since a user-understood epoch ([spec](https://mcap.dev/spec)).

## Recommendation

Schemas and encodings:

| Stream | Schema name | schema_encoding | message_encoding |
|---|---|---|---|
| Camera | `foxglove.CompressedImage` (`format="jpeg"`) | `protobuf` | `protobuf` |
| Joints | `sensor_msgs/msg/JointState` | `ros2msg` | `cdr` |

- Images: JPEG `CompressedImage`, not raw. Both viewers decode it natively. Raw is 3 bytes/pixel for rgb8 (from the [RawImage proto](https://github.com/foxglove/foxglove-sdk/blob/main/schemas/proto/foxglove/RawImage.proto)), so a 640x480 frame is about 921,600 bytes (estimate, arithmetic). Use `RawImage` only if lossless depth or mono16 is needed. Skip `CompressedVideo` for now (keyframe and no-B-frame rules).
- Joints: ROS 2 `JointState` because both viewers handle it (Foxglove URDF, Rerun Scalars). `foxglove.JointStates` is the fallback if we want one protobuf stack, accepting Rerun reflection-only. Every message lists every joint, in a fixed order, so the URDF layer works.
- Do not use plain JSON for the raw session log. Rerun has no documented JSON path.
- Topic naming: one topic per stream, namespaced and stable, e.g. `/arm/<arm_id>/joint_states` and `/camera/<cam_id>/image/compressed`. One schema per topic. `frame_id` set to the camera optical frame.
- Timestamp rules:
  - `log_time`: nanoseconds since Unix epoch, taken at capture on the recording host (monotonic-corrected to epoch), per stream, never reused across streams.
  - `publish_time`: equal to `log_time` unless the device gives a real hardware time, then use that. The spec requires `log_time` as fallback.
  - In-message stamp (`header.stamp` for JointState, `timestamp` for CompressedImage): set equal to the sensor capture time. Image panel sync, and Rerun's `ros2_timestamp` and `timestamp` timelines, read these.
  - Keep all four consistent within one stream so Plot (log time or header stamp) and Rerun timelines line up.

Write path (verified on 2026-12-14, see Live check below):

- Use the core `mcap.writer.Writer` for the whole file. The two helper writers are not needed and are not mixed.
- Image channel: `register_schema("foxglove.CompressedImage", "protobuf", <FileDescriptorSet bytes>)`, where the bytes come from `protoc --include_imports --descriptor_set_out` on the [foxglove proto](https://github.com/foxglove/foxglove-sdk/blob/main/schemas/proto/foxglove/CompressedImage.proto). Channel `message_encoding="protobuf"`. Message is the serialized protobuf.
- Joint channel: `register_schema("sensor_msgs/msg/JointState", "ros2msg", <msgdef text>)`, with the `Header` and `builtin_interfaces/Time` definitions appended after 80 `=` separator lines. Channel `message_encoding="cdr"`. Message is hand-built CDR (4 byte header `00 01 00 00`, little endian, alignment counted from after that header). About 10 lines (estimate) of Python.
- No `offered_qos_profiles` metadata was needed by Rerun.

## Live check

- Wrote a 2 s file: 20 JPEG frames at 10 Hz and 100 JointState messages (6 SO-101 joint names) at 50 Hz.
- `mcap` reader decoded the JointState back through `mcap-ros2-support`, names and positions intact.
- Rerun 0.46.1: `rerun mcap check` reported both channels ok, `rerun mcap info` listed the schemas and rates, and `rerun sample.mcap --web-viewer` showed 6 named joint position plots plus the image stream, unchanged.
- Foxglove was not opened (desktop app needs an account sign-in, not installed).

## Still unknown

- Whether Foxglove needs `offered_qos_profiles` on ros2 channels: not tested, Foxglove not opened.
- Foxglove docs do not say which Foxglove version first supported `foxglove.JointStates` for URDF; the 2.48.0 changelog only says it is supported.
- Rerun `foxglove` lens coverage of `JointStates`: not listed on the message formats page. Behavior is reflection-only per that page, not tested.
- Rerun 0.25 release date (blog gives only "1 year ago"). `rerun mcap convert` first-version not stated.
- Whether Rerun reads JSON-encoded MCAP at all: docs silent.
- Foxglove Image panel behavior when `log_time` and in-message stamp differ beyond sync: docs say sync uses the in-message stamp; display ordering not checked.
- URDF file source for the sample (Foxglove needs one for the 3D joint view; Rerun `urdf` decoder reads `/robot_description`).

## Links

- https://docs.foxglove.dev/docs/visualization/message-schemas/introduction
- https://docs.foxglove.dev/docs/visualization/message-schemas/joint-state
- https://docs.foxglove.dev/docs/visualization/message-schemas/joint-states
- https://docs.foxglove.dev/docs/visualization/panels/image
- https://docs.foxglove.dev/docs/visualization/panels/3d
- https://docs.foxglove.dev/docs/visualization/panels/plot
- https://docs.foxglove.dev/changelog/foxglove/v2.48.0
- https://github.com/foxglove/foxglove-sdk/tree/main/schemas/proto/foxglove
- https://mcap.dev/spec
- https://mcap.dev/spec/registry
- https://mcap.dev/guides/python/protobuf
- https://mcap.dev/guides/python/ros2
- https://github.com/foxglove/mcap/blob/main/python/mcap/mcap/writer.py
- https://github.com/foxglove/mcap/blob/main/python/mcap-protobuf-support/mcap_protobuf/writer.py
- https://github.com/foxglove/mcap/blob/main/python/mcap-ros2-support/mcap_ros2/writer.py
- https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/JointState.msg
- https://rerun.com/docs/reference/mcap/message-formats
- https://rerun.com/docs/reference/mcap/decoders-explained
- https://rerun.com/docs/reference/mcap/cli-reference
- https://rerun.com/blog/introducing-experimental-support-for-mcap-file-format
