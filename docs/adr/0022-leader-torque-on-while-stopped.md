# System 0 takes leader torque on while latched or not started

Status: accepted (CHI-1409, Chi's decision on CHI-1279 box 1, option A, 2026-12-18). Amends ADR 0010 (System 0's write API is frozen) and moves `SYSTEM0_API_VERSION` to 3.

## Context

During a takeover the person holds the leader arm with its torque off (`rplat.rescue.takeover`). A real leader whose torque is off and that no hand holds falls. Before this change, a stop, a stop signal, an interrupt, a loop-side fault (a robot read, an arm write, the recording, the policy worker) or the episode's end, while the person drove, left the leader's torque off: System 0 was latched or not started by then, and `System0.leader_torque(True)` refused at the gate like every other write. Only a fault the takeover's own tick raised, while System 0 was still armed and clear, turned it back on.

The other option was to turn torque on from the control loop before its abnormal-exit hold and at the episode's end, with no System 0 change. It cannot cover a stop that has already latched (an operator stop, a stop signal, a stop from another thread latch before anything else runs), and a stop is the likeliest way out while a person drives.

## Decision

`System0.leader_torque(True)` is taken while latched and while not started (stopped, or never started). `leader_torque(False)` keeps the arm's rules: refused while latched or not started, and refused when a stop (or a stop and a new start) lands after its gate.

Torque on is the safe direction. It holds the leader where it is: the Feetech adapter sets each servo's goal to its present position before it turns torque on (`FeetechArm.write_torque`), so nothing moves. The latch still means what it meant: no motion until a person clears it and motion starts again.

In detail:

- During a run, torque on still passes the write gate first, and the gate's holds stand (a watchdog that is dead or expired holds the station). Only the gate's refusal (`StopLatched`, `NotStarted`) no longer stops the on write, and a stop that lands after the gate does not refuse it either.
- A device that is not the fake it was at build (a fake rig whose device was swapped) still refuses torque on, latched or not. System 0 is built again for a real device.
- The write still runs outside the lock `hold` takes, under the leader lock (one leader call at a time), so a stalled leader never delays a stop.
- A failed on write holds the station, as any failed leader write does, and is always recorded as a System 0 event, `leader_torque_failed` (`on`, `reason`, `t_ns`), which the control loop writes into the session file: a hold that joins a latch already set (set before the call, or by a stop that lands as the write fails) records nothing new. A listener that raises on it never hides the write's own error.
- Every other write is still refused while latched or not started: `command`, `sync_leader`, `line_output`, `scene_reset` and torque off.

The takeover machine uses it at every way out while the person holds the leader: a fault in a tick turns torque on before the hold (a write that fails latches naming itself), a stop or an interrupt in a tick right after the hold, and anything the loop sees (a stop, a stop signal, an interrupt, a loop-side fault, the episode's end) when the loop ends the episode (`Takeover.episode_over`). A torque state that is unknown after a failed write is tried once more at the way out (in `_fault` for a fault in a tick, else in `episode_over`).

## What changes in the frozen surface

No shape changes: the fingerprint of version 3 is the one of version 2. The version moves because the behaviour behind `leader_torque` changes, and ADR 0010 counts a weakened safety test as a contract change. `tests/rules/frozen_contracts.json` records version 3 with the same fingerprint and this ADR.

Tests that probed the gate with `leader_torque(True)` now probe it with `leader_torque(False)`; the gate's rules for off and for every other write are unchanged. The new rules are held by `tests/safety/test_leader_torque_on_while_stopped.py` and `tests/rescue/test_takeover_leader_torque_at_every_way_out.py`.

## What it touches

- `rplat.safety.System0.leader_torque` (and `_device_gate`, the device swap check split out of `_write_gate`).
- `rplat.rescue.takeover`: `_fault`, `episode_over`, `_leader_on_at_end` (was `_hold_leader_at_fault`).
- No stored data changes. A session file may now hold a `leader_torque_failed` event; an event's type is a free name (`Event.type`), so the index takes it as it is and no schema changes.
- Adapters: none. An adapter's `torque_leader(True)` must hold the leader where it is (goal to the present pose first); the SO-101 leader and the fakes do.

## Considered Options

- Turn torque on from the loop before its hold, no System 0 change (option B on CHI-1279): leaves a stop that has latched first with the leader limp.
- Both, loop now and System 0 later (option C): two places to keep right, and the gap stays open until the second lands.
- Let System 0 take any leader write while latched: torque off would let a held leader fall, so off keeps the latch's rules.
