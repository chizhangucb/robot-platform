# System 0 refuses a row past its deadline

Amends ADR 0010 (System 0's write API is frozen): System 0's write API goes to version 2. `System0.command` takes an optional keyword `deadline_ns`, and `Step` gains `stale` (default `False`). Both are additive: a caller that omits `deadline_ns` gets exactly the version 1 behaviour.

## Why

A chunk row is meant for one moment. The control loop (A06) refuses a row whose deadline has passed, and since review round 2 of PR 26 it checks the clock as its last step before `System0.command`, with a margin for what System 0 recently took. That still left a gap: a check inside `command` (forward kinematics, the force read, a bus that stalls) that is slow once, with no slow calls before it, runs after the loop's check, so the row could reach the arm past its deadline. The loop can only see that afterwards. Only System 0 runs last before the write, so only System 0 can close it.

## What changes

- `command(target, *, deadline_ns=None)`. `deadline_ns` is on System 0's clock, the same clock as `Step.t_ns` (the station subtracts its epoch offset).
- With a deadline, System 0 reads its clock again as the very last step before the motor write, after every limit, the workspace check, the force check and the stop gate. At or past the deadline (`>=`) it refuses the target and writes the last applied pose instead: a hold, the same thing the loop does with a stale row. The write still happens, so the watchdog stays fed and the speed limit's clock moves on. `Step.applied` is that pose, `Step.clamped` is empty and `Step.stale` is `True`. `counts["stale"]` counts them.
- A stale row is not a fault: no latch, no stop, the next row goes through the checks as usual.
- Everything else is unchanged: the order of the limits, what latches, the stop gate before the write.

## The watchdog in the same change

Review of the deadline found a way a hold could hide an expired watchdog, so version 2 also tightens how System 0 feeds it. No shape changes (the fingerprint is the same); it enforces the watchdog rule that was already there.

- One expiry rule everywhere: silence at or past the timeout (`Watchdog.expired`). The thread used `>=`, the write gate `>`; a write landing exactly at the timeout could feed an expired watchdog. Both use the one rule now.
- A feed checks expiry first and only then stamps, under the watchdog's lock, the same lock the thread's trip decision takes (`Watchdog.feed`). Once expired, the watchdog trips and nothing revives it: a write that returns past the timeout (a 400 ms bus write across a 200 ms watchdog) latches and raises `StopLatched` instead of stamping, even if the thread has not woken yet.
- The stamp is when the write started, not when it returned: time stuck in a write is never watchdog credit.
- System 0 has one feed path, the end of `command`, so this covers rows, stale holds, homing and the loop's own holds alike.

## What it touches

- The control loop passes each policy row's deadline (`rplat.station.loop`) and records a stale `Step` as a stale row. It keeps its own margin, so System 0 refuses rarely, and keeps `row_sent_late` as a backstop for a write that itself returns past the deadline (the deadline guards when the write starts).
- Other callers (`rplat.safety.proof`, skills, teleop, tests) pass no deadline and behave as before.
- No stored data changes. Frames already carry a `stale` flag (A06).

## Considered Options

- Keep the gap and record it (round 2): the row still reaches the arm late. Rejected in review for safety-tier code.
- A callback System 0 calls before the write: more surface, and the caller's code would run inside System 0's lock.
- Raise on a missed deadline: an exception for an ordinary late row would end episodes. A hold is what every other stale row gets.

## Process

ADR 0010 asks for a change to a frozen surface to land in its own PR. The coordinator approved this one inside PR 26 (A06), since the loop is its only caller with a deadline and the tests that need it live there.

## Later changes

- 2026-12-16, PR 107 (B13) round 1, strict tightening, no shape change (the fingerprint is the same), Chi to confirm: `leader_torque` refuses anything but exactly True or False (a numpy bool too) before the gate and writes nothing (it was `bool(on)`, so `"off"` turned the leader on); a True or False among `command`'s or `sync_leader`'s numbers and a `deadline_ns` that is not a whole number are refused by name; fake or real is asked of each device itself, at build, at every gate, again right before torque on, at every baseline and, on a fake rig, before every write (`rplat.slots.is_fake`), so a class that says `FAKE` off its fake backend is refused and a device swapped since build refuses the gate (or holds, if motion already started) until System 0 is built again.
