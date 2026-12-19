# rplat PR plan

Status: **draft, waiting for Chi's go.** Nothing here is built, ticketed or spent yet.

- Spec: Linear ticket CHI-978 (moved from GitHub issue 1). Terms: `GLOSSARY.md`. Decisions: `docs/adr/`. Background and lessons: `PLAN.md`.
- This file wins over `PLAN.md` section 7 and 8 where they differ.
- A builder reads "Rules for every PR" and its own section, nothing else from this file.

## What changes

The scaffold at `528c7c5` (about 1,300 lines, 4 tests, broken `rplat` command) becomes the full platform in the spec, v0 to v2, sim-proven. 54 PRs in 4 phases, plus one proof run.

- **F, Foundations (11 PRs):** working command, CI, rules as checks, research, ADRs, frozen contracts, System 0, deploy, storage cap, one hand-run loop.
- **A, v0 loop (14 PRs):** one task on `sim6` from baseline to a confirmed gain, with lineage, by one command, visible in the web app.
- **B, v1 (15 PRs):** second arm and second policy by config, takeover and rescue, offline stations, twins, real adapters behind skips.
- **C, v2 (14 PRs):** fleet, rollouts, line signals, upper rungs, agents inside the fence, on-prem package, final proof, and an Isaac Lab simulator (C14, added 2026-12-15).

## Rules for every PR

- [ ] One builder session per PR, in a harness worktree, branched from main. Never stacked.
- [ ] Touch only the files your section lists. Need another file: ask the coordinator.
- [ ] `schema/` and `slots/` are frozen after F11. A change is a request to the coordinator and lands as its own safety-tier PR.
- [ ] New commands, routes, pages and adapters are **new files**, found by discovery (set up in F01, F07, F09). No PR edits a shared list.
- [ ] `pyproject.toml` and `uv.lock`: add deps only. On conflict, rebase and re-lock. Heavy deps are optional extras, lazy imported.
- [ ] Test first. Tests assert what a user can observe (records, files, reports, exit codes).
- [ ] Each PR lands the lesson tests for its area under `tests/lessons/`, named after the lesson (`PLAN.md` section 6).
- [ ] CI is offline: no network, no keys. Real adapters skip with the unmet requirement named.
- [ ] Live proof with a real service (Supabase, R2, Hugging Face) runs from the builder's Mac with the keys from 1Password (`secret-run robot-platform -- <command>`). Never print or commit a value.
- [ ] PR body names its Linear ticket, and pastes the unit, live and perf evidence.
- [ ] No em dashes. Commit style: short imperative subject.
- [ ] Anything that costs money, makes an account, changes a repo setting or is public: stop and ask the coordinator, who asks Chi.

### Proof boxes

- **Unit:** the named tests pass in CI on the exact head.
- **Live:** the scenario is run on the real surface (command line, API, simulator, browser) and the pass line is seen. Output pasted in the PR.
- **Perf:** metric, probe, and the number that fails. Measure main first and record it. Budgets below are my picks, not measured. A builder who finds one wrong says so with the measurement, and the coordinator countersigns any change.
- "Perf: none" means the PR has no hot path. The global budget still holds: full offline test suite under 10 min on CI (estimate).

### Tiers

From `~/.claude/rules/pstack-models.md`. Not restated here so the two cannot drift.

- **mechanical:** docs, config, CI.
- **ordinary:** most features.
- **safety:** core contracts, System 0, anything that can move a real arm or decides who may.
- F01 runs all three reviewers once, whatever its tier, to see what Grok adds.

### Gates that wait on Chi

No PR waits for a design review. These do wait, because they are hers:

| Gate | Where | What I bring |
| --- | --- | --- |
| Require CI on main | after F02 | one repo setting to click |
| First Railway deploy | F09 | price check from Railway's pricing page, monthly estimate |
| Google sign-in client | A13 | email link works without it; Google stays behind a skip until she approves |
| Any paid GPU job | B02, B11, B14, C04, C14 | HF Jobs vs RunPod estimate for that exact job. Sim-proven needs none |
| Planner and judge key | C06, C09 | only when the real adapters get their live run |
| Bench time, real motion | B13 | runbook. Read-only first. Motion needs a person's start |

Expected spend for sim-proven: Railway only. Everything else runs on free plans or this Mac. Estimate, not measured.

## Landing order and dependencies

```
F01 -> F02 -> F03
F04 -> F05 -> F06 -> F07 -> F08 -> F11 (freeze)
                      F07 -> F09, F10
after F11, in parallel:
  A01 -> A02 -> A03            A04 -> A05 -> A06 -> A07
  A08                          A09
  A10 (A03, A06) -> A11 (A08) -> A12 (all A01..A11)
  A13 (F09, A09) -> A14 (A12)
X1 proof run after A12
after A12, in parallel:
  B01 -> B02, B03              B04 -> B05 -> B06
  B07   B08 -> B09 -> B10      B11 (B08, B14)
  B12   B13 (B04)   B14        B15 last
after B15, in parallel:
  C01 -> C02                   C03   C04   C05
  C06 -> C07 -> C08            C09   C10   C11   C12
  C13 last                     C14 (B01, B08, B14), not needed by C13
```

- F04 starts at the same time as F01. Research does not need the command to work.
- B and C PRs with no arrow between them touch different directories and can run at once.
- Some B and C work only needs A-level pieces (B14, C05, C12). The coordinator may start those early when builders are free.

---

# Phase F: Foundations

## F01 Pilot: working `rplat` command

- Tier: ordinary. All three reviewers, once.
- [ ] Depends: none.
- [ ] Files: `src/rplat/cli/` (new package: `__init__.py`, `doctor.py`), `src/rplat/__init__.py`, `pyproject.toml` (script target, version source), `tests/cli/`.
- [ ] Change: a typer app with `--help`, `--version` and `doctor`. Command groups are discovered from modules in `rplat/cli/`, so later PRs add a file. Every command takes `--json`.
- [ ] Result: `doctor` lists each slot, its adapters, what is installed, what is missing and what each missing piece blocks.
- [ ] Unit: help exits 0; version matches package metadata; doctor JSON validates against a schema and names a missing extra with what it blocks.
- [ ] Live: fresh `uv sync`, then `uv run rplat --help`, `--version`, `doctor`, `doctor --json | python -m json.tool`. Pass: all exit 0, no traceback.
- [ ] Perf: `rplat --help` cold start. Probe: 10 runs, median. Fails above 500 ms. No heavy import (mujoco, numpy, sqlalchemy) at startup, checked by a test on `sys.modules`.

## F02 CI

- Tier: mechanical.
- [ ] Depends: F01.
- [ ] Files: `.github/workflows/ci.yml`, `pyproject.toml` (ruff, pytest config), `README.md` (how to run checks).
- [ ] Change: one workflow on push and PR: frozen `uv sync`, ruff, pytest with the network blocked.
- [ ] Result: every PR shows one required-ready check.
- [ ] Unit: a test that opens a socket fails under the CI config (proves the block).
- [ ] Live: open a throwaway PR with a failing test, see red; fix, see green. Close it.
- [ ] Perf: CI wall time. Probe: the Actions run. Fails above 10 min; today's baseline recorded.
- [ ] After merge: ask Chi to require this check on main.

## F03 Rules as checks

- Tier: mechanical.
- [ ] Depends: F02.
- [ ] Files: `tests/rules/` (new), `AGENTS.md`, `PLAN.md` (section 3 only).
- [ ] Change: three checks, then delete the prose they replace.
  - Em dash lint over every tracked file and, in CI, over the PR's commit messages.
  - Import boundary: a named list of vendor SDKs (boto3, sqlalchemy, anthropic, mujoco, pymodbus, lerobot, torch and so on) may be imported only under `rplat.adapters`. Starts with an allowlist of today's violations (`store/meta.py`, `store/blob.py`). The test fails if an allowlisted file stops violating, so the list can only shrink. F07 empties it.
  - Secrets: no tracked file matches a key pattern; `.env` is ignored.
- [ ] Result: `AGENTS.md` keeps only what a check cannot catch (commit only when asked, never make the repo public, where the tracker lives).
- [ ] Unit: each check has a failing fixture and a passing one.
- [ ] Live: on a scratch branch add an em dash, then a `import boto3` in `rplat/eval/`. Pass: CI goes red naming the file and the rule.
- [ ] Perf: rules tests under 5 s locally.

## F04 Research notes

- Tier: mechanical (reading and writing, no code). Sources must be primary and linked.
- [ ] Depends: none. Starts with F01.
- [ ] Files: `docs/research/` (one note per topic).
- [ ] Change: answer the seven questions in `PLAN.md` section 10: LeRobot dataset v3 layout and intervention flag; openpi and GR00T serving protocols; Feetech STS3215 protocol and library; STEP sequential test and its fallback; SkyPilot and HF Jobs launch and cost APIs; splat trainer and pose solver, licenses, Apple silicon or GPU; MCAP schemas that Rerun and Foxglove open unchanged.
- [ ] Result: each note ends with a recommendation, what is still unknown, and links.
- [ ] Unit: link check passes; every number has a source link or the word estimate.
- [ ] Live: for the MCAP note only, write a 2 second sample file and open it in Foxglove or Rerun. Pass: joints and one image stream display. Screenshot in the PR.
- [ ] Perf: none.

## F05 Technical ADRs

- Tier: ordinary. Design work, so it runs at the design setting in the model rules.
- [ ] Depends: F04.
- [ ] Files: `docs/adr/0007` to `0009`, `GLOSSARY.md` (new terms only).
- [ ] Change: three decisions: raw format (MCAP message schemas, timestamps per stream), action representation (space, reference, rotation form, frame, chunks), id scheme.
- [ ] Result: each ADR is one short paragraph plus considered options, in the style of 0001 to 0006.
- [ ] Unit: rules tests pass; glossary terms used as defined.
- [ ] Live: a prototype script writes one session with the chosen schemas and ids and reads it back. Pass: round trip equal. Script lives in the PR description, not the repo.
- [ ] Perf: none.

## F06 Schema v1

- Tier: safety.
- [ ] Depends: F05.
- [ ] Files: `src/rplat/schema/`, `tests/schema/`, `tests/test_core.py`.
- [ ] Change: close the record gaps in `PLAN.md` section 4. Workspace on every record. Per frame: three timestamps, commanded and applied action, control source, takeover phase, chunk provenance. Per episode: task version, trial plan id, rights, allowed exports, validity flags. Per session: norm stats id, inference config, tool versions. Member, role, exception, cost entry, feature status (sim-proven, hardware-proven). No vocabulary locked in constraints.
- [ ] Result: one typed model per glossary term; ids per ADR 0009.
- [ ] Unit: round trip for every record; a record with no workspace is refused; validity flags survive a derivation; generality tests (any fps, joint count, arm count).
- [ ] Live: `uv run python -c` builds one of each record and dumps JSON. Pass: validates against the exported JSON schema.
- [ ] Perf: build and serialize 10,000 frame records. Fails above 1 s.

## F07 Slot contracts, registry, conformance harness

- Tier: safety.
- [ ] Depends: F06.
- [ ] Files: `src/rplat/slots/`, `src/rplat/adapters/` (package skeleton, plus `blob/local`, `blob/s3`, `meta/sqlite`, `meta/postgres` moved out of `store/`), `src/rplat/store/`, `src/rplat/platform.py`, `src/rplat/config.py`, `tests/conformance/`, `tests/rules/` (empty the allowlist).
- [ ] Change: all 18 slots from the spec as interfaces with a capabilities manifest: robot (equipment profile), sensors, teleop, policy (observation spec, action spec, chunks, capability flags), planner, skills, simulator, renderer, data source, pipeline step, trainer, compute, judge, blob, meta, metrics, line I/O, login. Discovery by package scan of `rplat.adapters.<slot>` plus entry points for outside packages. One conformance test per slot with sections that switch on by declared capability. One in-memory fake per slot.
- [ ] Result: `rplat doctor` shows every slot with at least its fake.
- [ ] Unit: conformance green for every fake; an adapter in a temp outside package is found through its entry point; a real adapter with an unmet need skips and names it.
- [ ] Live: `rplat doctor --json`. Pass: 18 slots listed. Then S3 blob conformance against the real R2 bucket from the Mac. Pass: green, test keys cleaned up.
- [ ] Perf: discovery of all adapters. Fails above 200 ms. `rplat --help` budget from F01 still holds.

## F08 System 0

- Tier: safety.
- [ ] Depends: F07.
- [ ] Files: `src/rplat/safety/`, `tests/safety/`, `tests/lessons/motion_safety/`.
- [ ] Change: the one write boundary. Stop latch, motion gate, mandatory watchdog, joint, step, speed and workspace limits, optional force limit, start token check for real robots, hold on abnormal exit, torque-off only at a verified safe pose, commanded and applied action both returned. The robot slot's write method is reachable only from here, enforced by a rules test.
- [ ] Result: the platform refuses to run with any safety part missing.
- [ ] Unit: each limit clamps model output; latch stays set until cleared by a person; watchdog trips on a hung loop; removing the watchdog fails construction; a real-flagged robot with no start token is refused; a second write path fails the rules test.
- [ ] Live: script drives the fake robot at 100 Hz with out-of-range targets, then hangs. Pass: every sent command inside limits, hold within the watchdog time, latch set.
- [ ] Perf: added time per command. Probe: 100,000 calls. Fails above 50 microseconds median.

## F09 Deploy skeleton

- Tier: ordinary.
- [ ] Depends: F07.
- [ ] Files: `src/rplat/api/` (app factory, route discovery, `routes/health.py`), `src/rplat/cli/serve.py`, `Dockerfile`, `railway.toml`, `docs/runbooks/deploy.md`.
- [ ] Change: one container serving the API. Routes discovered from `api/routes/`. Every route but health requires login (the login slot, fake until A13). Railway builds from main.
- [ ] Result: a merged PR shows up at the Railway address within minutes.
- [ ] Unit: health is 200; any other path with no login is 401; app starts on SQLite and local folder with no network.
- [ ] Live: `docker build`, run, curl health locally. Then, after Chi's yes on cost, deploy and curl the Railway address. Pass: health 200, another path 401.
- [ ] Perf: container cold start to healthy. Fails above 20 s. Image size recorded.
- [ ] Gate: Railway price check goes to Chi before the first deploy.

## F10 Storage cap on R2

- Tier: ordinary.
- [ ] Depends: F07.
- [ ] Files: `src/rplat/store/quota.py`, `src/rplat/adapters/blob/s3.py`, `src/rplat/cli/storage.py`, `docs/runbooks/storage.md`, `tests/store/`.
- [ ] Change: Cloudflare cannot hard-cap R2 spend, so the platform does it.
  - A byte quota on the blob layer. A write that would pass the cap is refused before upload. Fails closed if usage cannot be read.
  - Usage is tracked in the meta store and reconciled against a real bucket listing by `rplat storage check`.
  - Default cap 8 GB, under R2's free 10 GB (figure from the [R2 pricing page](https://developers.cloudflare.com/r2/pricing/); builder confirms before hardcoding). Configurable.
  - A bucket lifecycle rule expires `tmp/` and conformance-test prefixes after 1 day.
  - Warning event at 80 percent.
- [ ] Result: `rplat storage status` prints used, cap and the largest prefixes.
- [ ] Unit: with moto, a write past the cap is refused and logged; reconcile corrects drift; unreadable usage blocks writes.
- [ ] Live: against real R2 with the cap set to 1 MB, upload 2 MB. Pass: refused, bucket unchanged. Lifecycle rule visible through `wrangler`.
- [ ] Perf: quota check per write. Fails above 5 ms (no bucket listing on the write path).

## F11 Walking skeleton and contract freeze

- Tier: safety.
- [ ] Depends: F06, F07, F08.
- [ ] Files: `src/rplat/adapters/robot/kinematic.py`, `src/rplat/adapters/simulator/kinematic.py`, `src/rplat/adapters/policy/scripted.py`, `tests/e2e/test_skeleton.py`, `docs/adr/0010-contract-freeze.md`.
- [ ] Change: the thinnest full loop, in one test: scripted policy on a pure numpy arm, through System 0, one session with two episodes written through the records, one trial result. Any contract gap found here is fixed in this PR. Then the freeze ADR.
- [ ] Result: the records were proven by a real run before ten lanes build on them.
- [ ] Unit: the skeleton test; every record it wrote has lineage fields filled.
- [ ] Live: run the test with `-s`. Pass: prints session id, two episode ids, outcome.
- [ ] Perf: skeleton test. Fails above 5 s.

---

# Phase A: v0 loop

Exit: `rplat demo` takes ball into tray on `sim6` from a scripted baseline to a confirmed gain, offline, every number with lineage.

## A01 Raw sessions: MCAP and Parquet index

- Tier: ordinary.
- [ ] Depends: F11.
- [ ] Files: `src/rplat/data/session.py`, `data/index.py`, `data/ringbuffer.py`, remove `data/episode.py` npz path, `tests/data/`.
- [ ] Change: one immutable MCAP per session per ADR 0007, every stream with its own timestamps, crash-safe episode commit. Parquet tables for session, episode, stream, label, event.
- [ ] Result: `rplat session show <id>` lists streams, rates and episodes.
- [ ] Unit: write then read is equal; kill mid-episode loses at most that episode; a sealed file refuses writes; index rebuilds from raw.
- [ ] Live: record 30 s of the kinematic arm with a synthetic camera, open the file in Foxglove or Rerun. Pass: streams display.
- [ ] Perf: write throughput with 3 cameras at 640x480, 30 fps plus joints at 100 Hz. Fails if the writer drops below real time on this Mac.

## A02 Integrity gate

- Tier: ordinary.
- [ ] Depends: A01.
- [ ] Files: `src/rplat/data/gate.py`, `src/rplat/adapters/pipeline_step/integrity.py`, `src/rplat/cli/data.py`, `tests/data/faults/`.
- [ ] Change: a gate over recorded sessions: stream rate, repeated frames, frame age, missing fields, timestamp order, warm-up frames. Blocks at use, with a recorded exception path.
- [ ] Result: `rplat data gate <session>` prints pass or each failed check.
- [ ] Unit: eight seeded faults, each caught by the check meant for it; a clean session passes; an exception excludes the session from clean comparisons.
- [ ] Live: gate a clean session and a seeded one. Pass: exit 0 and exit 1 with the fault named.
- [ ] Perf: gate time. Fails above 10 percent of session duration.

## A03 Dataset revisions, split and stats

- Tier: ordinary.
- [ ] Depends: A02.
- [ ] Files: `src/rplat/data/revision.py`, `data/derive.py`, `data/stats.py`, `data/loader.py`, `src/rplat/adapters/pipeline_step/` (trim idle, curate, mix, split, stats), `tests/data/`, `tests/lessons/datasets/`.
- [ ] Change: write-once revisions, derivations with source hash and operation, locked held-out set, split that refuses invalid, test-only and forced-handoff episodes, norm stats as a versioned artifact verified at use, model-free loader audit. Steps are config.
- [ ] Result: `rplat data revise --recipe x.yaml` makes a revision; `rplat data lineage <rev>` walks back to raw sessions.
- [ ] Unit: a revision cannot be changed; training data containing a held-out episode fails; pause, sync, blend and rewind frames never reach a training view; stale stats are refused.
- [ ] Live: build a revision from 20 sim episodes, try to add a held-out episode. Pass: refused and logged.
- [ ] Perf: derive a 200 episode revision. Fails above 30 s.

## A04 `sim6` station and the ball into tray cell

- Tier: ordinary.
- [ ] Depends: F11.
- [ ] Files: `src/rplat/adapters/robot/sim6.py`, `adapters/simulator/mujoco.py`, `adapters/renderer/mujoco.py`, `adapters/renderer/flat.py`, `adapters/sensors/sim.py`, `adapters/judge/sim_truth.py`, `src/rplat/assets/` (MJCF written here, hashed).
- [ ] Change: a 6 joint SO-101-like arm, a cell with ball and tray, three cameras (overhead, front, wrist), ground-truth judge, sim watchdog, seeded initial conditions.
- [ ] Result: `rplat sim view sim6` renders a frame to a PNG.
- [ ] Unit: robot, simulator, renderer, sensors and judge conformance; same seed gives the same episode; assets match their pinned hash.
- [ ] Live: step 500 ticks under the scripted policy, save three camera PNGs. Pass: ball visible, judge reports the outcome.
- [ ] Perf: sim steps per second with rendering off. Fails below 5 times real time. With three cameras on: fails below real time.

## A05 Station: discovery, snapshot, health

- Tier: ordinary.
- [ ] Depends: A04.
- [ ] Files: `src/rplat/station/discovery.py`, `station/snapshot.py`, `station/health.py`, `station/calibration.py`, `src/rplat/cli/station.py`, `tests/station/`, `tests/lessons/device_identity/`, `tests/lessons/calibration/`.
- [ ] Change: bind devices by unique id, reference image check per camera role, stream health at entry, hashed snapshot per session, calibration compared between device and file with one-step restore, camera bundle as one versioned object, skipped check as a recorded exception.
- [ ] Result: `rplat station snapshot` prints the hash; `rplat station check` is pass or a named block.
- [ ] Unit: swapped camera ids caught; missing reference fails; calibration mismatch blocks and restore fixes; changed snapshot lists dependents (empty for now).
- [ ] Live: on `sim6`, swap two cameras in config, run check. Pass: blocked, names both roles.
- [ ] Perf: `station check` on three cameras. Fails above 5 s.

## A06 Control loop and chunk executor

- Tier: safety.
- [ ] Depends: A01, A05.
- [ ] Files: `src/rplat/station/loop.py`, `station/executor.py`, `station/startpose.py`, `src/rplat/cli/run.py`, `tests/station/`, `tests/lessons/start_pose/`.
- [ ] Change: the local control loop at any rate, through System 0 only. Async chunk executor with provenance (model call id, offset), late and stale actions flagged. Auto-home and start-pose gate. Policy warm-up and reset at every episode. Jitter measured and stored.
- [ ] Result: `rplat run --station sim6 --policy scripted --episodes 3` records a session.
- [ ] Unit: every frame has control source and chunk provenance; a stale chunk is flagged not executed; off start pose blocks; policy state does not leak across episodes.
- [ ] Live: the command above. Pass: 3 episodes, gate from A02 passes on the result.
- [ ] Perf: loop jitter at 50 Hz on `sim6`. Probe: recorded tick times. Fails if p99 lateness is above 5 ms.

## A07 Teleop and collect

- Tier: ordinary.
- [ ] Depends: A06.
- [ ] Files: `src/rplat/adapters/teleop/` (keyboard, scripted expert, sim leader), `src/rplat/adapters/data_source/teleop.py`, `src/rplat/station/collect.py`, `station/coverage.py`, `src/rplat/cli/collect.py`, `tests/station/`.
- [ ] Change: collect episodes with any teleop adapter. Hands-free flow, labels after the episode, coverage map of initial conditions.
- [ ] Result: `rplat collect --station sim6 --teleop scripted_expert -n 20` gives 20 labelled episodes and a coverage summary.
- [ ] Unit: teleop conformance for all three; frames are tagged human; labels attach after commit; coverage counts match placements.
- [ ] Live: collect 20 episodes, print coverage. Pass: 20 committed, gate passes.
- [ ] Perf: none beyond A06's jitter budget, re-measured with teleop in the loop.

## A08 Trial plans and comparisons

- Tier: ordinary.
- [ ] Depends: F11.
- [ ] Files: `src/rplat/eval/plan.py`, `eval/stats.py`, `eval/sequential.py`, `eval/compare.py`, `src/rplat/cli/eval.py`, `tests/eval/`, `tests/lessons/eval/`.
- [ ] Change: frozen trial plans, paired and interleaved with alternating order on the same initial conditions. Wilson and paired-difference intervals, rule of three, a sequential test per the F04 note. A comparison spec checked before the run and against results. Under-powered results labelled exploratory. Placements tagged in or out of coverage.
- [ ] Result: `rplat eval compare <a> <b> --plan p` prints the difference with its interval.
- [ ] Unit: stats match hand-worked values and scipy; a plan cannot change after freeze; a result that breaks its spec is rejected; simulated power check of the sequential test's error rates.
- [ ] Live: compare two scripted policies of known success rates on the kinematic sim, 100 paired trials. Pass: the true difference is inside the interval.
- [ ] Perf: stats for 10,000 trials. Fails above 1 s.

## A09 Store: lineage, scoping, Postgres

- Tier: ordinary.
- [ ] Depends: F11.
- [ ] Files: `src/rplat/store/lineage.py`, `store/scope.py`, `src/rplat/adapters/meta/postgres.py`, `adapters/metrics/sqlite.py`, `supabase/migrations/`, `src/rplat/cli/lineage.py`, `tests/store/`.
- [ ] Change: lineage and impact queries (what depended on this snapshot), workspace scoping enforced in the store so a query cannot cross workspaces, Postgres adapter with migrations, metrics adapter.
- [ ] Result: `rplat lineage <any id>` prints the chain back to snapshot, revision, checkpoint and plan.
- [ ] Unit: meta and metrics conformance on SQLite; a cross-workspace read returns nothing; impact query lists every dependent.
- [ ] Live: meta conformance against the real Supabase database from the Mac. Pass: green, test rows removed.
- [ ] Perf: lineage query over 10,000 records on SQLite. Fails above 200 ms.

## A10 First trained policy

- Tier: ordinary.
- [ ] Depends: A03, A06.
- [ ] Files: `src/rplat/adapters/policy/bc_mlp.py`, `adapters/trainer/bc.py`, `adapters/compute/local.py`, `src/rplat/improve/checkpoint.py`, `improve/latency.py`, `src/rplat/cli/train.py`, `tests/improve/`, `tests/lessons/checkpoint/`.
- [ ] Change: a small numpy behaviour cloning policy and trainer run as a local job. Checkpoint artifact holds weights, norm stats id and execution settings, verified at start. Latency benchmark on the target host before it may run.
- [ ] Result: `rplat train --revision r --recipe bc.yaml` gives a checkpoint id.
- [ ] Unit: policy, trainer and compute conformance; changed execution settings are refused; a checkpoint with no latency result is refused by the loop.
- [ ] Live: train on 50 expert episodes, run 10 episodes on `sim6`. Pass: success rate above the random policy's.
- [ ] Perf: training on 50 episodes. Fails above 2 min on this Mac. Inference p99 fails above half the control period.

## A11 Recipes, ladder, ledger, promotion

- Tier: ordinary.
- [ ] Depends: A08, A10.
- [ ] Files: `src/rplat/improve/recipe.py`, `improve/ladder.py`, `improve/advisor.py`, `improve/preflight.py`, `improve/ledger.py`, `improve/promote.py`, `improve/queue.py`, `src/rplat/cli/improve.py`, `tests/improve/`, `tests/lessons/preflight/`.
- [ ] Change: recipes as config on rungs 1 and 2. Preflight before any job. Cost ledger with estimate, actual, a total cap and a per-job ask threshold. Stage advisor that reads a comparison and recommends continue, climb or stop. Promotion as a recorded step with automatic restore on regression.
- [ ] Result: `rplat promote <ckpt> --station sim6` records it; `rplat ledger` shows spend against the cap.
- [ ] Unit: a job over the threshold blocks until a yes; a job that would pass the cap is refused; advisor verdicts on three canned comparisons; a seeded regression restores the last good checkpoint.
- [ ] Live: promote a worse checkpoint, run the regression check. Pass: restored and logged.
- [ ] Perf: none.

## A12 One-command round and `rplat demo`

- Tier: ordinary.
- [ ] Depends: A01 to A11.
- [ ] Files: `src/rplat/improve/round.py`, `src/rplat/cli/round.py`, `cli/demo.py`, `tests/e2e/test_v0.py`, `README.md`.
- [ ] Change: a round is one command: baseline, collect, gate, revise, train, compare, advisor verdict, promote. `rplat demo` runs it on `sim6` offline.
- [ ] Result: the v0 stage test from the spec.
- [ ] Unit: `test_v0`: the gain's interval excludes zero, and every number in the report opens its full lineage.
- [ ] Live: fresh clone, `uv sync`, `uv run rplat demo` with the network off. Pass: ends with a promoted checkpoint and a comparison report.
- [ ] Perf: `rplat demo` wall time. Fails above 10 min on this Mac (estimate; baseline recorded on first green run).

## A13 Login, workspaces and roles

- Tier: safety (it decides who may start a session).
- [ ] Depends: F09, A09.
- [ ] Files: `src/rplat/adapters/login/` (fake, supabase), `src/rplat/api/auth.py`, `api/routes/workspace.py`, `api/routes/members.py`, `src/rplat/cli/login.py`, `cli/members.py`, `tests/api/`.
- [ ] Change: open sign-up by email link, own empty workspace on first login, roles Operator, Engineer, Admin that add up, station assignment, agent keys under the same roles. Every route checks role and workspace. Google sign-in behind a skip until Chi approves the client.
- [ ] Result: `rplat login`, `rplat members add`.
- [ ] Unit: login conformance; a new login sees nothing of another workspace; an unassigned Operator cannot start a session; an agent key has only its role's reach; every route except health is 401 without login (walks the route table).
- [ ] Live: against real Supabase from the Mac: two test logins, one adds the other as Operator. Pass: access appears only after the add. Test logins removed.
- [ ] Perf: auth check per request. Fails above 5 ms with a cached key.

## A14 Web app v0

- Tier: ordinary.
- [ ] Depends: A12, A13.
- [ ] Files: `src/rplat/api/routes/` (stations, sessions, rounds, comparisons), `src/rplat/api/web/` (templates and static), `tests/web/`.
- [ ] Change: plain server-rendered screens that call the same operations as the command line: Station, Collect with coverage map, Rounds, Compare. Works on a phone. No logic in the page.
- [ ] Result: the demo round is visible in a browser.
- [ ] Unit: each page renders from a seeded store; every action on a page has an API route (walks the forms).
- [ ] Live: run the demo, open each screen in a browser at desktop and phone width. Pass: real data, lineage link opens. Screenshots in the PR.
- [ ] Perf: page load on the seeded store. Fails above 500 ms server time.

## X1 Proof run: `no-prose`

- Not a PR by itself. Run once after A12, by the coordinator, with pstack's `no-prose` skill.
- [ ] Same real tasks with full, reduced and near-empty instructions, graded blind.
- [ ] Text that does not help is deleted (glossary, ADRs, `AGENTS.md`, this file's rules) in one mechanical PR.

---

# Phase B: v1

Exit: the v1 stage test (B15).

## B01 `sim7` and a second policy by config

- Tier: ordinary.
- [ ] Depends: A12.
- [ ] Files: `src/rplat/adapters/robot/sim7.py`, `adapters/policy/http.py`, `adapters/policy/fake_remote.py`, `src/rplat/assets/sim7/`, `tests/conformance/policy/`, `tests/lessons/generality/`.
- [ ] Change: a 7 joint arm with a different action space. A generic remote policy over HTTP with a fake server. Policy conformance sections for language, predicted futures (stored with the episode), remote and history.
- [ ] Result: the demo runs on `sim7` and on the remote policy with config changes only.
- [ ] Unit: conformance; `git diff` of the run shows config only; predicted frames are stored and readable.
- [ ] Live: `rplat demo --station sim7 --policy http`. Pass: completes.
- [ ] Perf: remote policy round trip on localhost. Fails above 10 ms overhead.

## B02 LeRobot policies and trainer

- Tier: ordinary.
- [ ] Depends: B01.
- [ ] Files: `src/rplat/adapters/policy/lerobot.py`, `adapters/trainer/lerobot.py`, `pyproject.toml` (optional extra), `tests/adapters/`.
- [ ] Change: ACT, SmolVLA and Diffusion through the `lerobot` extra, lazy imported. Skips when the extra is absent.
- [ ] Result: `rplat doctor` shows them and what they need.
- [ ] Unit: conformance with the extra installed locally; clean skip without it; preflight catches a silent fallback init.
- [ ] Live: with the extra on this Mac, train ACT for a few hundred steps on sim data on CPU and run one episode. Pass: runs end to end. Quality is not the bar here.
- [ ] Perf: ACT inference latency on this Mac recorded. No fail number until a target host exists.

## B03 openpi and GR00T clients

- Tier: ordinary.
- [ ] Depends: B01, F04.
- [ ] Files: `src/rplat/adapters/policy/openpi.py`, `adapters/policy/gr00t.py`, `tests/adapters/fake_servers/`.
- [ ] Change: clients for both serving protocols as found in F04, tested against fake servers that speak the same wire format.
- [ ] Result: both listed by `doctor`, needing a running service.
- [ ] Unit: conformance against the fakes; chunk timing and provenance filled.
- [ ] Live: run an episode on `sim6` against each fake server. Pass: completes. Real servers are listed in `docs/NEEDS.md`.
- [ ] Perf: client overhead per call. Fails above 5 ms on localhost.

## B04 Takeover

- Tier: safety.
- [ ] Depends: A07.
- [ ] Files: `src/rplat/rescue/takeover.py`, `src/rplat/station/blend.py`, `tests/rescue/`, `tests/lessons/takeover/`.
- [ ] Change: the takeover state machine: follower holds, leader driven to the follower pose, matched cue, release after 1 s, blend over 0.5 s, tolerance not exact match. Every transition time-bounded and naming what timed out. A flag disables leader drive. Every frame tagged with its phase.
- [ ] Result: a person, or the sim leader, takes over mid-episode and hands back with no jump.
- [ ] Unit: every state and timeout; no step larger than the System 0 limit across any transition; phase tags correct; takeover frames train, pause, sync and blend frames do not.
- [ ] Live: scripted takeover on `sim6` mid-episode. Pass: max joint step at handover under the limit, episode completes.
- [ ] Perf: handover adds no loop lateness beyond A06's budget.

## B05 Monitors, queue and escalation

- Tier: ordinary.
- [ ] Depends: B04.
- [ ] Files: `src/rplat/rescue/monitors.py`, `rescue/queue.py`, `rescue/failure.py`, `rescue/escalation.py`, `src/rplat/adapters/judge/rule.py`, `src/rplat/cli/rescue.py`, `tests/rescue/`.
- [ ] Change: three monitors (stuck, failing, drift alarm), a rescue queue across stations, failure labels from a failure judge with a trivial detector beside any learned one, the six-step escalation ladder.
- [ ] Result: `rplat rescue queue` lists stations waiting for a person.
- [ ] Unit: a seeded stuck episode is caught within its time bound; queue order across five stations; repeated failures climb the ladder.
- [ ] Live: seed a stuck episode on one of three sim stations. Pass: queued, rescued by scripted takeover, frames marked for training.
- [ ] Perf: monitor cost per tick. Fails above 1 ms.

## B06 Rescue and failures screens

- Tier: ordinary.
- [ ] Depends: B05, A14.
- [ ] Files: `src/rplat/api/routes/rescue.py`, `api/routes/failures.py`, `api/web/rescue/`, `api/web/failures/`, `tests/web/`.
- [ ] Change: the rescue console, takeover and label screens built for hands-full use, and the failures list.
- [ ] Result: one person covers several sim stations from the browser.
- [ ] Unit: pages render; every action has an API route.
- [ ] Live: rescue the seeded stuck episode from the browser at phone width. Pass: episode resumes. Screenshots.
- [ ] Perf: live status update lag. Fails above 1 s.

## B07 Offline station and sync

- Tier: ordinary.
- [ ] Depends: A12.
- [ ] Files: `src/rplat/station/agent.py`, `station/buffer.py`, `src/rplat/store/sync.py`, `src/rplat/cli/agent.py`, `tests/station/`, `tests/store/`.
- [ ] Change: the station agent program. Runs the loop locally, buffers records and blobs when the server is unreachable, syncs outbound when it returns. Idempotent, resumable.
- [ ] Result: `rplat agent run` on a station machine.
- [ ] Unit: network cut mid-session loses nothing; replayed sync makes no duplicates; quota from F10 holds during sync.
- [ ] Live: run a session against a local server, kill the server mid-session, restart it. Pass: session completes, server ends with the same records and file hashes.
- [ ] Perf: sync throughput recorded. Buffer write adds no loop lateness.

## B08 Twin: scene, fidelity levels, evidence gates

- Tier: ordinary.
- [ ] Depends: A04.
- [ ] Files: `src/rplat/twin/scene.py`, `twin/fidelity.py`, `twin/gates.py`, `src/rplat/cli/twin.py`, `tests/twin/`, `tests/lessons/sim/`.
- [ ] Change: `scene.yaml` where every value has a source tag. Fidelity levels L1 to L3. Three evidence gates in order: geometry, contact, image match. Every sim verdict carries its validity scope. "Too good to be true" check.
- [ ] Result: `rplat twin status <station>` prints level, gates passed and what the twin may decide.
- [ ] Unit: a value with no source is refused; gates cannot be skipped out of order; a verdict above the twin's level is refused; a 100 percent result on a hard task is flagged.
- [ ] Live: build an L1 twin of `sim6`. Pass: status shows L1 and blocks an L2-only decision.
- [ ] Perf: none.

## B09 Twin: system ID and randomization

- Tier: ordinary.
- [ ] Depends: B08.
- [ ] Files: `src/rplat/twin/sysid.py`, `twin/randomize.py`, `tests/twin/`.
- [ ] Change: system identification with residuals and a held-out check. Domain randomization as config.
- [ ] Result: an L2 twin calibrated against a "real" sim with hidden parameters reports how far off it still is.
- [ ] Unit: recovers hidden friction and mass within a stated tolerance; held-out residual reported; a bad fit fails the contact gate.
- [ ] Live: calibrate against the hidden-parameter sim. Pass: residual printed and under the tolerance.
- [ ] Perf: system ID run. Fails above 5 min on this Mac.

## B10 Twin: failure reproduction and generated data

- Tier: ordinary.
- [ ] Depends: B09.
- [ ] Files: `src/rplat/twin/reproduce.py`, `twin/generate.py`, `src/rplat/adapters/data_source/sim_generator.py`, `tests/twin/`.
- [ ] Change: replay a failed episode's initial condition in the twin. Generate sim episodes for co-training, with action distributions compared against real demos before use.
- [ ] Result: `rplat twin reproduce <episode>`, `rplat twin generate`.
- [ ] Unit: a seeded failure reproduces; generated data with a shifted action distribution is refused; generated episodes carry their source through derivations.
- [ ] Live: reproduce one failure and generate 50 episodes. Pass: co-trained checkpoint trains and the mix is visible in lineage.
- [ ] Perf: generation rate. Fails below 5 episodes per minute on this Mac.

## B11 Capture to splat

- Tier: ordinary.
- [ ] Depends: B08, B14, F04.
- [ ] Files: `src/rplat/twin/capture.py`, `twin/poses.py`, `twin/splat.py`, `twin/align.py`, `src/rplat/adapters/renderer/splat.py`, `tests/twin/`.
- [ ] Change: the full path: capture guide, pose solve, splat training as a job through the compute slot, scale and frame alignment to the calibrated cameras, image-equivalence gate per view. Tools per the F04 note, behind extras.
- [ ] Result: `rplat twin capture`, `rplat twin splat`.
- [ ] Unit: with a fake trainer, the pipeline stages chain and the gate rejects a misaligned result; alignment recovers a known transform.
- [ ] Live: capture frames rendered from `sim6` (so truth is known), run the pipeline with the fake compute and, if the tools run on Apple silicon, the real trainer on a tiny scene. Pass: alignment error under tolerance. A real GPU run is a paid job and goes to Chi first.
- [ ] Perf: none sim-side. Real training cost and time are estimates in the PR, labelled.

## B12 More data sources

- Tier: ordinary.
- [ ] Depends: A03.
- [ ] Files: `src/rplat/adapters/data_source/` (lerobot_import, rollout, watch), `src/rplat/cli/import_.py`, `tests/data/`.
- [ ] Change: import a LeRobot dataset as sessions with rights and provenance. Autonomous rollout and watch mode as data sources.
- [ ] Result: `rplat import lerobot <path or repo>`.
- [ ] Unit: data source conformance; imported data passes or fails the gate honestly; rights recorded; a fixture dataset round trips.
- [ ] Live: import a small public LeRobot dataset from Hugging Face on the Mac. Pass: sessions listed, gate result printed.
- [ ] Perf: import rate. Fails below 10 times real time.

## B13 SO-101 adapters

- Tier: safety.
- [ ] Depends: B04, F04.
- [ ] Files: `src/rplat/adapters/robot/so101.py`, `adapters/teleop/so101_leader.py`, `adapters/teleop/gamepad.py`, `adapters/sensors/uvc.py`, `tests/adapters/fake_feetech/`, `docs/runbooks/bench-readonly.md`, `docs/runbooks/bench-motion.md`.
- [ ] Change: Feetech bus robot adapter, leader arm teleop with auto-sync, UVC camera by unique id, gamepad. Register writes are transactional and read back. All tested against a fake bus that speaks the protocol.
- [ ] Result: adapters ready for a bench session, hardware-proven still zero.
- [ ] Unit: conformance against the fake bus; a failed read-back rolls back; real adapters skip naming the hardware; the real-flagged robot refuses motion with no start token.
- [ ] Live: full `sim` substitute only: run the takeover flow with the fake bus as follower and leader. Pass: completes. The bench runbooks are the real live proof, run later by a person.
- [ ] Perf: bus read and write cycle on the fake. Real numbers wait for the bench.

## B14 Compute adapters and paid job tracking

- Tier: ordinary.
- [ ] Depends: A11.
- [ ] Files: `src/rplat/adapters/compute/` (fake_cloud, skypilot, hf_jobs, ssh), `src/rplat/improve/jobs.py`, `tests/improve/`, `tests/lessons/training_jobs/`.
- Split (PR 77): B14 ships fake_cloud and ssh. The SkyPilot and HF Jobs adapters wait on branch `b14-cloud-adapters` and come back with the first real GPU run (CHI-1032).
- [ ] Change: training on this machine, a rented GPU or an on-prem box by config. Checkpoints mirrored during the job, resume by default, every paid resource tracked to termination, leftovers alert, estimates from measured throughput.
- [ ] Result: `rplat jobs list` shows state, cost so far and anything still running.
- [ ] Unit: compute conformance on `fake_cloud` with failures on demand; a dropped job resumes from the mirror; a leftover resource raises an alert; real adapters skip.
- [ ] Live: a `fake_cloud` job that fails mid-run. Pass: resumes, ledger shows both attempts, nothing left running. Real cloud runs wait for Chi's yes.
- [ ] Perf: none.

## B15 v1 stage test

- Tier: ordinary.
- [ ] Depends: B01 to B14.
- [ ] Files: `tests/e2e/test_v1.py`, `tests/faults/`, `src/rplat/eval/regression.py`, `eval/acceptance.py`, `src/rplat/cli/accept.py`.
- [ ] Change: the v1 stage test, a regression suite, and an acceptance report per station.
- [ ] Result: one document signs off a station.
- [ ] Unit: `test_v1`: same task on `sim7` and a second policy by config only; a seeded stuck episode is rescued and its takeover frames train; an L2 twin reports its residual; a station survives a network cut.
- [ ] Live: `rplat accept --station sim6` writes the report. Pass: every number in it links to lineage.
- [ ] Perf: `test_v1` wall time. Fails above 15 min (estimate).

---

# Phase C: v2

Exit: the v2 stage test (C13). That is done.

## C01 Sites, templates and cross-site comparison

- Tier: ordinary.
- [ ] Depends: B15.
- [ ] Files: `src/rplat/fleet/site.py`, `fleet/template.py`, `fleet/compare.py`, `src/rplat/cli/fleet.py`, `tests/fleet/`.
- [ ] Change: create stations from one template, group by site, compare across stations and sites to tell a station problem from a policy problem.
- [ ] Result: `rplat fleet create --template t -n 10 --sites 2`.
- [ ] Unit: ten stations match the template; a seeded bad station stands out in the comparison; workspaces stay isolated.
- [ ] Live: create ten sim stations, run 20 trials each. Pass: comparison table with intervals, bad station flagged.
- [ ] Perf: ten sim stations in parallel on this Mac. Fails if total time is above 3 times one station's.

## C02 Rollouts

- Tier: safety (it changes what stations run).
- [ ] Depends: C01.
- [ ] Files: `src/rplat/fleet/rollout.py`, `tests/fleet/`.
- [ ] Change: a rollout moves a promoted checkpoint across stations in steps, canary first, with automatic rollback on regression.
- [ ] Result: `rplat rollout start <ckpt>`, `rplat rollout status`.
- [ ] Unit: a seeded regression at the canary stops the rollout and restores it; no station past the canary changed; a good checkpoint reaches all ten.
- [ ] Live: roll a regressing checkpoint to ten sim stations. Pass: only the canary ran it, and it is restored.
- [ ] Perf: none.

## C03 Changeover and line signals

- Tier: ordinary.
- [ ] Depends: B15.
- [ ] Files: `src/rplat/fleet/changeover.py`, `src/rplat/adapters/line_io/` (fake_plc, modbus, opcua), `tests/fleet/`.
- [ ] Change: a changeover checklist for moving a station to a new task. Cycle start and done through the line I/O slot. Modbus TCP and OPC UA behind extras.
- [ ] Result: `rplat changeover start`, and a station that waits for the line.
- [ ] Unit: line I/O conformance on the fake PLC and on a local Modbus test server; a skipped changeover step blocks.
- [ ] Live: fake PLC raises cycle start, the station runs an episode and raises done. Pass: both signals logged with times.
- [ ] Perf: signal to motion start. Fails above 100 ms on the fake.

## C04 Upper rungs

- Tier: ordinary.
- [ ] Depends: B15.
- [ ] Files: `src/rplat/adapters/trainer/` (dagger, recap_lite, residual_rl, distill), `recipes/`, `tests/improve/`.
- [ ] Change: the remaining ladder rungs as recipes: DAgger weighted, RECAP-lite, residual RL head, distill.
- [ ] Result: each recipe runs a round on `sim6` by config.
- [ ] Unit: trainer conformance for each; a scripted baseline and a simpler rung sit beside every result.
- [ ] Live: run each recipe once on `sim6`. Pass: completes with a comparison. A gain is not required.
- [ ] Perf: each recipe's round. Fails above 15 min on this Mac (estimate).

## C05 Exports and retention

- Tier: ordinary.
- [ ] Depends: A03, F04.
- [ ] Files: `src/rplat/data/export/` (lerobot_v3, gr00t, rlds), `data/retention.py`, `src/rplat/cli/export.py`, `tests/data/`.
- [ ] Change: exports as derived views, refused where an episode's allowed exports say no. Retention rules that never touch a raw session still referenced.
- [ ] Result: `rplat export lerobot <revision>`.
- [ ] Unit: the LeRobot export loads in a LeRobot dataset reader (with the extra); the standard intervention flag survives; a disallowed episode is refused; retention keeps anything with dependents.
- [ ] Live: export the demo revision and load it with LeRobot on the Mac. Pass: frame counts match.
- [ ] Perf: export rate. Fails below 20 times real time.

## C06 Cell tool server and planner tiers

- Tier: ordinary.
- [ ] Depends: B15.
- [ ] Files: `src/rplat/agent/server.py`, `agent/permissions.py`, `src/rplat/adapters/planner/` (none, rule, fake_llm, local_vlm, frontier), `adapters/skills/` (scripted, policy_skill), `tests/agent/`.
- [ ] Change: a per-cell MCP tool server with versioned tools and R0 to R2 permission levels. Planner tiers behind it. Skills slot. Agents get a fixed verb set on a separate logged channel.
- [ ] Result: `rplat agent serve --station sim6`; switching planner is config plus a comparison.
- [ ] Unit: planner and skills conformance; an R0 key cannot call an R2 tool; every call is logged; real model adapters skip naming the key.
- [ ] Live: an MCP client lists tools and runs a two-skill task on `sim6` with the rule planner. Pass: completes, calls logged.
- [ ] Perf: tool call overhead. Fails above 20 ms.

## C07 Fence and Experimenter

- Tier: safety.
- [ ] Depends: C06.
- [ ] Files: `src/rplat/agent/fence.py`, `agent/experimenter.py`, `agent/grid.py`, `tests/agent/fence/`.
- [ ] Change: the fence, enforced in the operation layer, not the agent: held-out set, judges, thresholds, safety limits, reset and verify code, own budget. An Experimenter that proposes and runs rounds inside a budget, a plain grid search baseline, and an independent re-run of any claimed gain.
- [ ] Result: `rplat experiment run --budget n`.
- [ ] Unit: the five fence attempts from the spec each fail closed and are logged; the budget cannot be raised by the agent; a claimed gain that does not re-run is rejected.
- [ ] Live: a fake-LLM Experimenter and the grid search run the same budget on `sim6`. Pass: report says which won, with intervals.
- [ ] Perf: none.

## C08 Agent-authored motion

- Tier: safety.
- [ ] Depends: C07.
- [ ] Files: `src/rplat/agent/motion.py`, `agent/dryrun.py`, `tests/agent/`, `tests/lessons/agent_motion/`.
- [ ] Change: motion written by an agent is a reviewed, hashed artifact bound to a station and its calibration. Dry-run is a tested contract with I/O tripwires. Real motion still needs a start token.
- [ ] Result: `rplat motion submit`, `rplat motion review`.
- [ ] Unit: an unreviewed or changed artifact is refused; a calibration change voids the binding; a dry run that touches the write boundary trips and fails.
- [ ] Live: submit, review and run a motion on `sim6`; edit one byte and retry. Pass: second run refused.
- [ ] Perf: none.

## C09 More judges, factory metrics

- Tier: ordinary.
- [ ] Depends: B15.
- [ ] Files: `src/rplat/adapters/judge/` (human, vlm, value), `src/rplat/eval/judge_validation.py`, `eval/factory.py`, `tests/eval/`.
- [ ] Change: human label, VLM and value-model judges. A judge's verdicts count only after validation against human labels. Factory metrics (cycle time, throughput, interventions per hour).
- [ ] Result: `rplat judge validate <judge>`.
- [ ] Unit: judge conformance; an unvalidated judge is refused by a comparison; validation and scoring use separate sessions.
- [ ] Live: validate the rule judge against sim truth on 100 episodes. Pass: agreement reported with its interval.
- [ ] Perf: none.

## C10 Remaining screens

- Tier: ordinary.
- [ ] Depends: C01, C07, C09.
- [ ] Files: `src/rplat/api/routes/` (experiments, acceptance, fleet, tasks), `api/web/` (same), `tests/web/`.
- [ ] Change: Define, Experiments, Acceptance and Fleet screens on real data, phone-friendly.
- [ ] Result: everything in the command line is visible in the browser.
- [ ] Unit: every page renders; every web action exists in the API; every CLI command has a route (walks both tables).
- [ ] Live: open each screen after a ten-station run, desktop and phone width. Pass: real data. Screenshots.
- [ ] Perf: fleet page with ten stations. Fails above 500 ms server time.

## C11 On-prem package

- Tier: ordinary.
- [ ] Depends: F09, B07.
- [ ] Files: `deploy/compose.yaml`, `deploy/README.md`, `tests/deploy/`.
- [ ] Change: docker compose with the server, Postgres and an S3-compatible store, for a site with no cloud access.
- [ ] Result: `docker compose up` gives the whole platform on one box.
- [ ] Unit: compose file validates; the server starts against the bundled services.
- [ ] Live: compose up on the Mac with the network off, run the demo against it. Pass: demo completes.
- [ ] Perf: compose up to healthy. Fails above 60 s after images are present.

## C12 Second storage and metrics adapters

- Tier: ordinary.
- [ ] Depends: A09.
- [ ] Files: `src/rplat/adapters/metrics/clickhouse.py`, `adapters/blob/` (generic S3 options for B2), `tests/adapters/`.
- [ ] Change: ClickHouse metrics adapter and generic S3 settings, behind extras.
- [ ] Result: both listed by `doctor`.
- [ ] Unit: conformance against a local ClickHouse container when present, skip otherwise; blob conformance under moto with B2-style settings.
- [ ] Live: metrics conformance against local ClickHouse in Docker. Pass: green.
- [ ] Perf: insert 100,000 metric points. Fails above 5 s.

## C13 v2 stage test and close-out

- Tier: ordinary.
- [ ] Depends: C01 to C12.
- [ ] Files: `tests/e2e/test_v2.py`, `tests/faults/`, `docs/NEEDS.md`, `docs/runbooks/`, `docs/status.md`.
- [ ] Change: the v2 stage test, the full fault-injection pass, the list of everything that needs hardware, a credential or money with its exact switch, and the feature table with sim-proven and hardware-proven columns.
- [ ] Result: the build is sim-proven by one command.
- [ ] Unit: `test_v2`: ten stations across two sites from one template; canary rollout rolls back on a seeded regression; line signals through the fake PLC; exports load in a LeRobot reader. Every seeded fault is caught by its own check.
- [ ] Live: fresh clone, network off: `uv run pytest` and `uv run rplat demo`. Then the deployed app shows the same build. Pass: all green.
- [ ] Perf: full offline suite. Fails above 10 min on CI, slow tests marked and run nightly if needed.

## C14 Isaac Lab simulator

- Tier: ordinary. Linear: CHI-1020.
- [ ] Depends: B01 (a second arm proves the simulator slot), B08 (the scene description), B14 (rented GPUs and paid job tracking). C13 does not wait for it.
- [ ] Files: `src/rplat/adapters/simulator/isaac_lab.py`, `src/rplat/adapters/simulator/isaac_server/` (the part that runs next to Isaac Lab), `src/rplat/adapters/simulator/fake_isaac.py`, `pyproject.toml` (optional extra), `tests/conformance/simulator/`, `tests/adapters/`.
- [ ] Change: `simulator: isaac_lab` as a second real simulator. Isaac Lab needs an NVIDIA RTX GPU (check NVIDIA's current requirements; at the time of writing Isaac Sim needs RT cores, so A100 and H100 do not qualify), so it runs on a rented GPU through B14 or an on-prem box over `ssh`, and the station on this Mac talks to a small server next to it. The `sim6` cell (arm, ball, tray) is built from the same scene description the twin uses, so the two simulators run the same task. Episodes run in sim time, so network delay slows a run but never changes it. Every command still goes through System 0. CI uses a fake server.
- [ ] Result: the `sim6` task runs on Isaac Lab with config changes only, and its results sit next to MuJoCo's for the same seeds and policy.
- [ ] Unit: simulator conformance on the fake server; `git diff` of the run shows config only; the real adapter skips with the unmet requirement named (no NVIDIA GPU); a dropped connection to the server ends the episode with a named reason and leaves the arm held.
- [ ] Live: CI and the Mac run against the fake server. One real run on a rented RTX GPU, after Chi's yes and capped at 5 USD: `rplat run --station sim6-isaac --policy scripted -n 10`. Pass: completes, success rate reported next to MuJoCo's on the same seeds, GPU released and the ledger shows the cost.
- [ ] Perf: sim steps per second end to end on the rented GPU. Fails below 30 per second, real time for a 30 Hz episode (estimate).

---

## What stays unproven after this plan

- Anything on a real arm. Hardware-proven starts at zero.
- Real GPU training, real Isaac Lab runs beyond the one capped proof run, real splat training, real openpi and GR00T servers, real planner and judge models. Adapters exist and skip.
- Google sign-in, until the OAuth client is approved.
- Perf budgets are picks. The first green run of each sets the real baseline.
- Whether Sonnet medium holds for ordinary PRs. If more than about 1 in 4 bounce at first review, Chi hears before anything steps up.
