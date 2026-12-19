# Leader drive needs a leader with an engaged signal

Status: accepted (CHI-1410, Chi's decision on CHI-1279 box 2, option A, 2026-12-18). Amends ADR 0010 (slot interfaces are frozen) and moves `SLOTS_VERSION` to 3.

## Context

With leader drive on, takeover turns the leader's torque off only into a person's hand: at release, on a reading that says the person holds the leader (`engaged`). A reading that is not engaged once the person has the arm is a let-go, and the leader's torque goes back on (`rplat.rescue.takeover`).

An SO-101 leader with no pedal reads `engaged=True` on every reading: it has no button, and nothing else can tell whether a hand is on it. On such a leader both checks do nothing. Torque goes off `release_s` after the match whether or not anyone holds the arm, and a person who lets go is never seen, so the leader falls. Nothing in the slot said whether a device's `engaged` could ever be False.

## Decision

A teleop device states whether its readings can say the person let go: the capability `engaged_signal`, read through the device's `has`. `Takeover.bind` refuses leader drive (`LoadRefused`) on a device that does not state it, naming the fix: fit a pedal to the leader, or turn leader drive off.

- `engaged_signal` is flag only: it describes the device, and no conformance section can make a device let go. `Teleop.FLAG_ONLY_CAPABILITIES` holds it.
- `SO101Leader` lists it in its class capabilities, and its `has` answers for the instance: only while it has a pedal. A pedal can be swapped for another after the leader is built, but never taken away (`pedal = None` is refused), so a leader bound with an engaged signal keeps it. The fake-bus leader inherits the rule.
- The keyboard (the deadman key) and the gamepad (the enable button, released or stale) state it. The sim leader states it and reads `engaged` from an attribute a script can set. The fake teleop and the scripted expert always read engaged and do not.
- Teleop without takeover, and takeover with leader drive off, never ask for it: a pedal-free leader still drives the follower, and the person still hands back from the console.

## What changes in the frozen surface

`Teleop.KNOWN_CAPABILITIES` gains `engaged_signal` and `Teleop.FLAG_ONLY_CAPABILITIES` is new (`{"engaged_signal"}`). No method, signature or value type changes. `tests/rules/frozen_contracts.json` records slots version 3 with its fingerprint and this ADR; `tests/conformance/test_registry.py` lists the new flag-only capability.

`Adapter.has` reads the class, one answer for every instance. `SO101Leader.has` is the one adapter that narrows it for an instance: it can answer no where the manifest says yes, never yes where the manifest says no. The registry check (declared capabilities are known ones) is unchanged.

## What it touches

- `rplat.slots.hardware.Teleop`: the capability lists.
- `rplat.rescue.takeover.Takeover.bind`: the refusal.
- Adapters: `so101_leader` and `so101_leader_fakebus` (the `pedal` property and `has`), `keyboard`, `gamepad`, `gamepad_fake`, `sim_leader` (`engaged`).
- A bench run of takeover with leader drive on a real SO-101 leader now needs a pedal, or leader drive off. No stored data changes.

## Considered Options

- A. `Takeover.bind` refuses leader drive when the leader has no engaged signal: chosen. It fails closed at wiring time, leaves plain teleop pedal-free, and names the fix in the refusal.
- B. `SO101Leader` requires a pedal whenever it is used for takeover (its constructor, or a takeover-only factory, refuses `pedal=None`): the adapter cannot tell a takeover build from a teleop one, and the gap stays open for any other leader that always reads engaged.
- C. Keep pedal-free leader drive, but never turn torque off without an explicit console "I have it" press (a release button instead of a pedal). Left for a later ticket if a pedal is not practical at the bench; it would be another way to state `engaged_signal`.
