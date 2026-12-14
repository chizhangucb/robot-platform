# Contracts frozen after the walking skeleton

F11 ran the thinnest full loop once before ten lanes build on the contracts: a scripted policy drives a pure numpy arm through System 0, one session holds two trial episodes, and every record is written through `rplat.schema` into the meta store and read back (`tests/e2e/test_skeleton.py`). Three surfaces are now frozen: the schema records, the slot interfaces and manifests, and System 0's write API. A change to any of them needs a new ADR and a version bump, and `tests/rules/test_contract_freeze.py` fails CI on a change that has neither.

## What is frozen

| Surface | Version | What the check fingerprints |
| --- | --- | --- |
| Schema records | `rplat.schema.SCHEMA_VERSION` | the exported JSON schema of every record and of the frame (field names, types, required fields, defaults, frozen fields), the id prefix table, the word lists in `rplat.schema.vocab` |
| Slot interfaces and manifests | `rplat.slots.SLOTS_VERSION` | the 18 slots; per interface its methods and signatures, abstract and required methods, known and flag-only capabilities, capability methods and motor-write methods; the value types slots pass (`EquipmentProfile`, `Observation`, `PolicyInput` and the rest); the registry calls |
| System 0's write API | `rplat.safety.SYSTEM0_API_VERSION` | `System0`'s public methods and signatures, `Step`, `SafetyLimits`, the safety errors, the stop latch, the station registry, the start token check, and the fixed bounds (`CLAMPS`, `MAX_POSE_AGE_S`, `MAX_WATCHDOG_S`, `MAX_TOKEN_LIFETIME_NS`) |

The fingerprint covers shapes, not source, so a refactor inside a surface stays free. Behaviour behind the shapes (validators, the order of System 0's limits, what each conformance section asserts) is held by `tests/schema`, `tests/safety`, `tests/conformance` and the skeleton test. Weakening one of those tests is a contract change too.

## How a change happens after the freeze

1. A change request to the coordinator, landed as its own safety-tier PR, never inside a lane's PR.
2. That PR adds an ADR: what changes, why, and which stored data and adapters it touches.
3. It bumps the surface's version and adds that version to `tests/rules/frozen_contracts.json` with its fingerprint and the ADR's path. Older entries stay.
4. A change to what a raw session file holds also bumps the file's `format_version` (ADR 0007).

Adding counts: a new optional field, record type, word, slot or capability. That is usually one short ADR, but never silent.

## Gaps the skeleton found, fixed before the freeze

- **A scripted policy could not have a checkpoint.** `ExecutionSettings.norm_stats_id` and `PolicyLoad.norm_stats_id` were required ids, but a scripted policy reads raw values and has no norm stats; making some up would mean making up a dataset revision too. Both are now required and nullable: always stated, `None` only for a policy that does not normalize. A policy adapter that normalizes refuses to load without them.
- **Stream ids were random.** ADR 0007 rebuilds the stream table from the raw file, and a random id turns every rebuild into duplicates. A stream id is now derived from session id and topic (`rplat.schema.stream_id`), like an event id, and checked on every stream.
- **Lineage could be repointed.** `update` could change which checkpoint an episode or trial names, or which snapshot a session ran under, after the result existed. The lineage fields are now frozen: `Session` station, snapshot and digest; `Episode` session, station, index, task and version, trial plan and index, checkpoint; `Trial` plan, index, checkpoint, station; `Checkpoint` task, policy adapter, execution settings, parent, dataset revision, recipe, training job; `PolicyCall` session, episode, checkpoint, action spec hash; `Stream` session and topic. Outcomes, labels, validity flags and fields that fill in as a session runs stay mutable.

## Settled by the skeleton

- A sim station's monotonic clock may be sim time. The simulator adapter (`clock`) and System 0 (`clock_ns`) then read the same clock, `Observation.t` included, and the watchdog guards sim time. A station with any real device uses `time.monotonic`.
- Record times are the monotonic clock plus the epoch offset measured at session start (ADR 0007). `Step.t_ns` and `Observation.t` are monotonic; the station adds the offset.
- An absolute `joint_position` chunk column `<role>/<joint>` drives the equipment profile's `joint_order` entry of the same name. A joint no column drives fails closed.

## Not frozen yet

- The raw MCAP writer and reader, the Parquet index, and bulk storage of frames (A01). Frames are schema records, but no store holds them yet: the skeleton keeps them in memory and counts the ADR 0007 sequence numbers itself.
- The meta store refusing a `put` that changes a frozen field. `update` and assignment refuse; a `put` of a rebuilt record with the same id still overwrites. Compare-and-set in the store goes with A09.
- Set-once fields, such as `Trial.episode_id`, empty until the trial runs (A08).
- The layout of `StationSnapshot.safety_profile` and building `SafetyLimits` from it (A05). The skeleton writes the `SafetyLimits` fields as they are and reads them back equal.
- The control loop and chunk executor: observation to policy input, conversion of delta, velocity and pose parts (A06). The skeleton handles absolute joint positions only.
- `FAKE` means both "moves nothing real" and "tests only": the kinematic arm is a fake, so choosing a sim robot by config would need `allow_fakes`. The robot slot is not chosen by config yet (A04, A05).
- API routes, CLI output, start token issuing and roles (F09, A13).

## Considered Options

- Freeze by prose and review only: drifts the first time a lane needs one more field. A failing check holds.
- Fingerprint the source files: every comment or refactor would trip it.
- Freeze after A12 runs a whole round: ten lanes would build on moving contracts, the top risk in `PLAN.md` section 11.
