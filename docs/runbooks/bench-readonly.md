# Bench session 1: SO-101 read-only

A person at the bench runs this. Nothing in it writes to a servo, turns torque on or off, or moves the arm. An agent
may read the output, never run it remotely. Hardware-proven stays at zero until a person has run it and filed the
record below.

Goal: confirm what B13 assumed but F04 could not settle, and capture what the motion session needs (USB serial
numbers, model numbers, calibration ranges, bus timing, camera and gamepad ids).

## Before you start

- The station runs this repo at the B13 merge commit or later, with `uv sync`.
- Install the bus library into the station's environment: `uv pip install pyserial`. It is not a dependency yet
  (see the B13 PR).
- Both arms powered, nothing in their reach. Leave torque as it is: if a servo reads torque on, do not move that arm
  by hand and stop at step 4.

## 1. Find the bus adapters by USB serial number

Plug in only the follower's bus board, then run:

```
uv run python -c "from serial.tools import list_ports; [print(p.device, p.serial_number, p.description) for p in list_ports.comports()]"
```

Write down the follower's serial number. Unplug it, plug in the leader's board, run it again. With both plugged in,
run it once more: each serial number must appear exactly once (the adapter refuses a number that matches two ports).

## 2. Ping, model number and torque state (reads only)

```
uv run python - <<'PY'
from rplat.adapters.robot._feetech import ADDR_MODEL, ADDR_TORQUE, ADDR_PRESENT, FeetechBus, SerialTransport, unword, position
for name, sn in (("follower", "<FOLLOWER SERIAL>"), ("leader", "<LEADER SERIAL>")):
    bus = FeetechBus(SerialTransport.open_by_serial(sn))
    try:
        for s in range(1, 7):
            bus.ping(s)
            print(name, s, "model", unword(bus.read(s, ADDR_MODEL, 2)), "torque", bus.read(s, ADDR_TORQUE, 1)[0],
                  "pos", position(bus.read(s, ADDR_PRESENT, 2)))
    finally:
        bus.close()
PY
```

Pass: all twelve servos answer. Record every model number. B13 expects 777 (STS3215 per LeRobot's table, not
confirmed by F04); if they read anything else, stop and report the number, do not change the code at the bench.

## 3. Stop conditions

Stop and report if any servo does not answer, reads a different model number, reads torque 1 when you expected 0,
or the script raises. Do not retry writes of any kind.

## 4. Calibration ranges (torque must read 0 on that arm)

Run this, then move each joint slowly by hand through its full range, one at a time, and the gripper open to closed.
Press Ctrl-C when done.

```
uv run python - <<'PY'
from rplat.adapters.robot._feetech import FeetechBus, SerialTransport, ADDR_PRESENT, position
bus = FeetechBus(SerialTransport.open_by_serial("<SERIAL>"))
lo, hi = {}, {}
try:
    while True:
        for s, b in bus.sync_read(range(1, 7), ADDR_PRESENT, 2).items():
            p = position(b); lo[s] = min(lo.get(s, p), p); hi[s] = max(hi.get(s, p), p)
except KeyboardInterrupt:
    print({s: (lo[s], hi[s]) for s in lo})
finally:
    bus.close()
PY
```

Then set each joint to the pose you want to call zero and read once more (step 2's script). Record per joint: servo
id, `lo`, `hi`, `zero`, and whether the joint's positive direction (per the SO-101 docs) matches increasing ticks
(`sign` 1) or not (-1). A range that jumps across 4095 to 0 is a finding: B13 refuses such a calibration, and the fix
(a homing offset write) is a separate, reviewed change.

## 5. Bus timing

```
uv run python - <<'PY'
import time, statistics
from rplat.adapters.robot._feetech import FeetechBus, SerialTransport, ADDR_PRESENT
bus = FeetechBus(SerialTransport.open_by_serial("<FOLLOWER SERIAL>"))
ms = []
for _ in range(1000):
    t = time.perf_counter(); bus.sync_read(range(1, 7), ADDR_PRESENT, 2); ms.append((time.perf_counter() - t) * 1e3)
bus.close()
ms.sort(); print("p50", statistics.median(ms), "p99", ms[989], "max", ms[-1])
PY
```

Record p50, p99 and max with the machine's load average. A control step costs about three of these (read joints,
write goals, read goals back), so this sets the real control rate (B13 assumes 30 Hz).

## 6. Cameras and gamepad (reads only)

- Cameras: on Linux, `ls -l /dev/v4l/by-id/`; record each camera's name ending `-video-index0` and which role it
  is (top, wrist). On macOS, `system_profiler SPCameraDataType -json` and record each `spcamera_unique-id`; B13 has
  no macOS camera backend yet, so this is input for that decision.
- Gamepad: `uv pip install pygame`, then `uv run python -c "import pygame; pygame.joystick.init(); [print(i, pygame.joystick.Joystick(i).get_guid(), pygame.joystick.Joystick(i).get_name()) for i in range(pygame.joystick.get_count())]"`.
  Record the GUID and name, and with a short script note which axis and button numbers the sticks, d-pad and the
  right shoulder button report (B13's default layout is an assumption).

## Record

File one Linear ticket (team CHI, project Robot Platform) titled "Bench read-only record" with: date, who ran it,
station OS, both USB serial numbers, twelve model numbers, the calibration table, the timing numbers with load, the
camera ids by role, the gamepad GUID and layout, and every stop condition met.
