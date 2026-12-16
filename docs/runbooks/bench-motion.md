# Bench session 2: SO-101 motion and takeover

Real motion. A person stands at the arm for the whole session, with the arm's power switch in reach, and gives every
start with a start token from the station (ADR 0005). No agent starts motion, issues a token or runs this remotely.
Run it only after the read-only session (`bench-readonly.md`) is filed and Chi has said go.

## Preconditions (all of them, or stop)

- The read-only record is filed: both USB serial numbers, model numbers 777 on all twelve servos (or the code was
  changed in a reviewed PR to match), a calibration for each arm, and bus timing.
- A calibration file per arm in the `{"joints": [...]}` form (`rplat.adapters.robot._feetech.parse_calibration`).
- pyserial installed in the station's environment.
- The person giving the start holds an Operator or Admin role assigned to this station, and is the one at the arm.
- The workspace around the arm is clear. Nothing is attached to the gripper.

## Limits for the first motion

Narrower than anything the adapters allow. Use these in the safety settings:

- `max_speed`: 0.5 rad/s per joint (0.5 per second on the gripper).
- `max_step`: 0.02 per step.
- `watchdog_s`: 0.3.
- `safe_pose`: the pose recorded as zero in the read-only session, `safe_pose_tol` 0.05.
- Control rate: 30 Hz, or lower if the read-only timing p99 times three is above 25 ms.

## 1. Connect, read only

Build `SO101Robot(usb_serial, calibration)` and `SO101Leader(usb_serial, calibration)` and connect both. Connect
writes nothing; check `robot.events` shows `connected` with the torque state you expect. Read `robot.observe()` a few
times and compare with the arm.

## 2. First torque on, through System 0 only

Build `System0(robot, limits, station_id=..., workspace_id=..., teleop=leader)`. The person at the station presses
the station's start (its token comes from `issue_start_token` under their own login). Start System 0 with that
token. Check in `robot.events`: six `register_write` events (each goal set to where the servo is), then six
`torque_write` events, every one `ok: true`. The arm must not move when torque comes on. If it moves, cut power.

## 3. One small move

Command the arm 0.05 rad on the wrist roll and back, one step at a time through `System0.command`. Watch the arm.
Stop System 0, then `torque_off` at the safe pose (it refuses anywhere else). Check the torque-off events read back 0.

## 4. Faults stop through System 0

With motion started and the arm still: unplug the follower's USB cable. The next command must raise `BusLost` and
latch System 0 with that reason; torque stays on (the servos hold their last goal). Plug back in, connect again; a
person clears the latch, and a new start needs a new token.

## 5. Takeover with leader auto-sync

Run the takeover flow (`rplat.rescue.takeover`) with `leader_drive` on, a policy holding a pose, and the person ready
on the leader. Pass: the leader is driven to the follower's pose with no jump, the cue comes, the leader goes limp
after about 1 s, the person moves it and the follower follows, handback returns the arm to the policy smoothly, and
the System 0 log shows no hold. Record the `handover_report` (every `max_step_fraction` at most 1).

## Abort

Cut power at any surprise. Every software stop holds with torque on: the arm keeps its pose and nothing more is
sent. Torque goes off only through `torque_off` at the safe pose, or by the person cutting power.

## Record

File one Linear ticket (team CHI, project Robot Platform) titled "Bench motion record" with: date, who gave each
start, the limits used, the events from steps 2 to 4, the takeover's System 0 log and handover report, and anything
that surprised you. Only then does B13 count as hardware-proven.
